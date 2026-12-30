"""
Primitives shared by the rd (ray-driven), pd (pixel-driven separable
footprint) and dd (distance-driven) projectors: dtype helpers, grids,
rotated coordinates, ray set-up and interval overlaps, and the one place
numba is imported.

Variables
---------
Stems and affixes follow the package variable library (nx, d_pix,
x_bnd_arr, ang, na, nu, du, su, u_arr, DSO, DSD, p, o, r_org, r_hat).
Symbols used only in the projectors:

    cos_ang, sin_ang  float     cosine and sine of the gantry angle
    mag               float     fan/cone magnification DSD/(DSO - o)
    fan               bool      divergent (True) or parallel (False) beam
    bp                bool      back projection (scatter) instead of
                                forward projection (gather)
    *_drv, *_orth     -         driving and orthogonal axis (dd)
    t*_entry, t*_exit float     ray parameter where a ray enters and
                                leaves the image (or one slab of it)
    t*_next, t*_step  float     next boundary crossing and step (rd)
    t0, t1, t2, t3    float     sorted corners of a trapezoid (pd)

Conventions
-----------
Image
    img[ix, iy(, iz)], centred on the origin. Voxel ix spans
    [x_bnd_arr[ix], x_bnd_arr[ix + 1]] with x_bnd_arr = boundspace(nx,
    d_pix).
Gantry
    At angle ang the source sits at DSO*(cos ang, sin ang, 0) and the
    detector centre at -(DSD - DSO)*(cos ang, sin ang, 0). The detector u
    axis is (-sin ang, cos ang, 0) and v is z. Parallel-beam rays travel
    along (cos ang, sin ang, 0) through u*(-sin ang, cos ang, 0).
Sinogram
    2-D sino[ia, iu]; 3-D sino[ia, iv, iu], so each view sino[ia] is a
    detector frame (rows v, columns u) as a camera stores it. The line
    geometry is sino[i_sp, i_sz, iv, iu]. Arguments keep the order
    (nu, nv, du, dv, su, sv).
Rotated coordinates (pd, dd)
    p = -sin*x + cos*y   (along u)
    o =  cos*x + sin*y   (towards the source)
    A point projects to u = mag*p, v = mag*z with mag = DSD/(DSO - o);
    mag = 1 for parallel beams.
Detector shifts
    su and sv are in bins: a shift su moves every bin by su*du. Source
    positions of the line geometry (src_p_arr, src_z_arr) are in [length].
Forward projection
    Returns line integrals [value*length]. rd samples the line integral at
    each bin centre; pd and dd return its average over the bin.
Back projection
    The exact adjoint A^T of the matching forward projector, multiplied by
    default by bp_norm = du*dv/(na*d_pix**ndim). Pass norm=False for the
    bare adjoint (iterative reconstruction).
dtype
    Images and sinograms are float32 (as_float32). Distances DSO and DSD
    are float64 so rays stay accurate when DSO is very large.

numba
-----
njit and prange come from here. Without numba they fall back to a
do-nothing decorator and range, so every projector still runs (slowly).
HAVE_NUMBA says which one is in use.
"""

import numpy as np

try:
    from numba import njit, prange
    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False

    def _identity_decorator(func):
        """Return func unchanged."""
        return func

    def njit(*args, **kwargs):
        """Stand-in for numba.njit when numba is not installed."""
        if args and callable(args[0]):
            return args[0]                # used as @njit
        return _identity_decorator        # used as @njit(...)

    prange = range


# Rays with |direction component| <= EPS are parallel to that axis
EPS = np.float32(1e-6)


# ----------------------------------------------------------------------------
# dtype and shape helpers (Python side)
# ----------------------------------------------------------------------------
def as_float32(*args):
    """Return each argument as a float32 scalar or C-contiguous array."""
    out = []
    for x in args:
        if np.isscalar(x):
            out.append(np.float32(x))
        else:
            out.append(np.ascontiguousarray(x, dtype=np.float32))
    return out


def check_fov(img_shape, d_pix, DSO):
    """
    Check that every voxel lies in front of a divergent-beam source.

    Parameters
    ----------
    img_shape : tuple of int
        Image shape; only the first two axes are used.
    d_pix : float
        Voxel size [length].
    DSO : float
        Source-to-isocentre distance [length].

    Raises
    ------
    ValueError
        If the image half-diagonal is not smaller than DSO.
    """
    r_max = 0.5*d_pix*np.hypot(img_shape[0], img_shape[1])
    if r_max >= DSO:
        raise ValueError(f"image half-diagonal ({r_max:g}) must be smaller "
                         f"than DSO ({DSO:g})")


def upsample(img, factor):
    """Repeat each voxel factor times along every axis."""
    for ax in range(img.ndim):
        img = np.repeat(img, factor, axis=ax)
    return img


def block_sum(img, factor):
    """Sum blocks of factor voxels along every axis (adjoint of upsample)."""
    shape = []
    for n in img.shape:
        shape += [n//factor, factor]
    return img.reshape(shape).sum(axis=tuple(range(1, 2*img.ndim, 2)))


def bp_norm(na, d_pix, du, dv=1.0, ndim=2):
    """Return the default back-projection scale du*dv/(na*d_pix**ndim)."""
    return np.float32(du*dv/(na*d_pix**ndim))


# ----------------------------------------------------------------------------
# Grids
# ----------------------------------------------------------------------------
@njit(inline='always', cache=True)
def censpace(n, d=1.0, s=0.0):
    """Return n cell centres, spacing d, centred on s (float32)."""
    arr = np.arange(n, dtype=np.float32)
    arr *= d
    arr += (s - d*((n - 1)*np.float32(0.5)))
    return arr


@njit(inline='always', cache=True)
def boundspace(n, d=1.0, s=0.0):
    """Return the n + 1 boundaries of n cells, spacing d, centred on s."""
    arr = np.arange(n + 1, dtype=np.float32)
    arr *= d
    arr += (s - d*(n*np.float32(0.5)))
    return arr


@njit(inline='always', cache=True)
def det_censpace(n, d, s_bins):
    """Return detector bin centres; the shift s_bins is in bins."""
    return censpace(n, d, s_bins*d)


@njit(inline='always', cache=True)
def det_boundspace(n, d, s_bins):
    """Return detector bin boundaries; the shift s_bins is in bins."""
    return boundspace(n, d, s_bins*d)


# ----------------------------------------------------------------------------
# Rotated coordinates and fan projection (pd, dd)
# ----------------------------------------------------------------------------
@njit(fastmath=True, inline='always', cache=True)
def rot_p(x, y, cos_ang, sin_ang):
    """Return the coordinate along the detector u axis."""
    return -sin_ang*x + cos_ang*y


@njit(fastmath=True, inline='always', cache=True)
def rot_o(x, y, cos_ang, sin_ang):
    """Return the coordinate along the central ray, towards the source."""
    return cos_ang*x + sin_ang*y


@njit(fastmath=True, inline='always', cache=True)
def proj_fan(p, o, DSO, DSD):
    """Return the flat-detector position u = DSD*p/(DSO - o) of (p, o)."""
    return DSD*p/(DSO - o)


# ----------------------------------------------------------------------------
# Rays (rd) and ray directions (pd, dd weights)
# ----------------------------------------------------------------------------
@njit(fastmath=True, inline='always', cache=True)
def ray_par_2d(cos_ang, sin_ang, u):
    """Return origin (x, y) and unit direction of the parallel ray at u."""
    return -sin_ang*u, cos_ang*u, cos_ang, sin_ang


@njit(fastmath=True, inline='always', cache=True)
def ray_vec_fan(cos_ang, sin_ang, u, v, DSD):
    """Return the source-to-detector vector of detector point (u, v)."""
    return -DSD*cos_ang - u*sin_ang, -DSD*sin_ang + u*cos_ang, v


@njit(fastmath=True, inline='always', cache=True)
def ray_cone_3d(cos_ang, sin_ang, u, v, DSO, DSD):
    """
    Return origin and unit direction (float64) of a cone-beam ray.

    The origin is moved to the point of the ray nearest the isocentre, so
    ray parameters stay of the order of the image size even for DSO ~ 1e8
    (a float32 origin at the source loses about DSO*6e-8 in position).
    Pass v = 0 for a fan-beam ray.
    """
    c = np.float64(cos_ang)
    s = np.float64(sin_ang)
    r_x_vec = -DSD*c - u*s
    r_y_vec = -DSD*s + u*c
    r_z_vec = np.float64(v)
    inv_len = 1.0/np.sqrt(r_x_vec*r_x_vec + r_y_vec*r_y_vec
                          + r_z_vec*r_z_vec)
    r_x_hat = r_x_vec*inv_len
    r_y_hat = r_y_vec*inv_len
    r_z_hat = r_z_vec*inv_len
    src_x = DSO*c
    src_y = DSO*s
    t0 = -(src_x*r_x_hat + src_y*r_y_hat)
    return (src_x + t0*r_x_hat, src_y + t0*r_y_hat, t0*r_z_hat,
            r_x_hat, r_y_hat, r_z_hat)


@njit(fastmath=True, cache=True)
def dd_weight_arr(cos_ang, sin_ang, u_arr, v_arr, DSD, fan, x_drv):
    """
    Return the distance-driven path-length weight per bin, (nv, nu).

    The weight is |r|/|r_orth|, the path length through one slab of the
    orthogonal axis per unit voxel size, for the ray r through the bin
    centre. x_drv=True means slabs are rows of constant y (r_orth = r_y).
    Parallel beams give 1/|sin| or 1/|cos| (v_arr is ignored).
    """
    nu = u_arr.size
    nv = v_arr.size
    w = np.empty((nv, nu), dtype=np.float32)
    for iv in range(nv):
        for iu in range(nu):
            if fan:
                rx, ry, rz = ray_vec_fan(cos_ang, sin_ang, u_arr[iu],
                                         v_arr[iv], DSD)
            else:
                rx, ry, rz = cos_ang, sin_ang, np.float32(0.0)
            r_orth = abs(ry) if x_drv else abs(rx)
            w[iv, iu] = np.sqrt(rx*rx + ry*ry + rz*rz)/r_orth
    return w


@njit(fastmath=True, inline='always', cache=True)
def cos_psi(u, v, DSD):
    """Return the cosine between the ray to (u, v) and the central ray."""
    return DSD/np.sqrt(DSD*DSD + u*u + v*v)


@njit(fastmath=True, inline='always', cache=True)
def sort4(a, b, c, d):
    """Return four scalars in increasing order (5-comparator network)."""
    if a > b:
        a, b = b, a
    if c > d:
        c, d = d, c
    if a > c:
        a, c = c, a
    if b > d:
        b, d = d, b
    if b > c:
        b, c = c, b
    return a, b, c, d


@njit(fastmath=True, inline='always', cache=True)
def trap_cdf(x, t0, t1, t2, t3):
    """
    Return the integral from -inf to x of the unit-height trapezoid with
    corners t0 <= t1 <= t2 <= t3 (ramps may have zero width).
    """
    if x <= t0:
        return 0.0
    if x >= t3:
        return 0.5*(t3 + t2 - t1 - t0)
    if x < t1:
        return 0.5*(x - t0)*(x - t0)/(t1 - t0)
    if x <= t2:
        return 0.5*(t1 - t0) + (x - t1)
    return 0.5*(t3 + t2 - t1 - t0) - 0.5*(t3 - x)*(t3 - x)/(t3 - t2)


@njit(fastmath=True, inline='always', cache=True)
def trap_overlap(a, b, t0, t1, t2, t3):
    """Return the integral of the unit trapezoid over [a, b]."""
    return trap_cdf(b, t0, t1, t2, t3) - trap_cdf(a, t0, t1, t2, t3)


# ----------------------------------------------------------------------------
# Ray/box intersection (rd)
# ----------------------------------------------------------------------------
@njit(fastmath=True, inline='always', cache=True)
def intersect_slab(r_org, r_hat, r_min, r_max):
    """
    Return the ray-parameter interval in which r_org + t*r_hat lies in
    [r_min, r_max]. A ray parallel to the slab gives (-inf, inf) inside it
    and the empty interval (inf, -inf) outside.
    """
    if abs(r_hat) > EPS:
        t1 = (r_min - r_org)/r_hat
        t2 = (r_max - r_org)/r_hat
        return min(t1, t2), max(t1, t2)
    if r_min <= r_org and r_org <= r_max:
        return -np.inf, np.inf
    return np.inf, -np.inf


@njit(fastmath=True, inline='always', cache=True)
def entry_index(r_org, r_hat, t_entry, r_min, d_pix, n):
    """Return the voxel index at the ray entry point, clamped to [0, n-1]."""
    r = r_org + t_entry*r_hat
    ir = int(np.floor((r - r_min)/d_pix))
    return min(max(ir, 0), n - 1)


@njit(fastmath=True, inline='always', cache=True)
def step_init(r_org, r_hat, ir, r_min, d_pix):
    """
    Return the Amanatides-Woo stepping state (ir_dir, tr_step, tr_next)
    along one axis. Axes the ray is parallel to get infinite tr_step and
    tr_next, so they are never chosen.
    """
    if abs(r_hat) > EPS:
        if r_hat > 0:
            ir_dir = 1
            r_next = r_min + (ir + 1)*d_pix
        else:
            ir_dir = -1
            r_next = r_min + ir*d_pix
        return ir_dir, d_pix/abs(r_hat), (r_next - r_org)/r_hat
    return 1, np.inf, np.inf


# ----------------------------------------------------------------------------
# Interval overlap (pd, dd)
# ----------------------------------------------------------------------------
@njit(fastmath=True, inline='always', cache=True)
def overlap(a_l, a_r, b_l, b_r):
    """Return the length of [a_l, a_r] & [b_l, b_r] (0 if disjoint)."""
    return max(min(a_r, b_r) - max(a_l, b_l), 0.0)


@njit(inline='always', cache=True)
def bin_range(bnd_arr, r_min, r_max):
    """
    Return the half-open index range [i0, i1) of the cells of bnd_arr that
    overlap [r_min, r_max]; cells that only touch at an edge are excluded.
    """
    n = bnd_arr.size - 1
    i0 = np.searchsorted(bnd_arr, r_min, side='right') - 1
    i1 = np.searchsorted(bnd_arr, r_max, side='left')
    return max(i0, 0), min(i1, n)
