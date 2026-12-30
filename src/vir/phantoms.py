"""
Phantoms: exact voxelised circles, spheres and convex polyhedra
(partial-volume fractions), sums of spheres from a table, and closed
triangle meshes. vir reads no files: load an STL mesh with vos.read_stl and
pass the triangles here.

Variables
---------
Stems and affixes follow the package variable library (shape, d_pix, rho,
S, C). Symbols used only here:

    C                 (3,)        circle [x0, y0, r] [length]
    S                 (4,)        sphere [x0, y0, z0, r] [length]
    P                 (n_pl, 4)   convex polyhedron, planes [n, d] with the
                                  inside n.x <= d
    spheres           (n_s, 5)    sphere table [x, y, z, r, value]
    n_quad            int         Gauss-Legendre nodes per axis
    tri               (n_tri, 3, 3)  triangle mesh, vertices [length],
                                  counter-clockwise seen from outside
    n_sub             int         samples per voxel edge in x and y

Conventions
-----------
Volumes are img[ix, iy, iz] centred on the origin, the grid of vir.proj.
Binary (inside or not) masks are in vir.image.masks.
"""

import numpy as np

from vir.proj.pf import njit


def _gauss(n):
    """Return Gauss-Legendre nodes on [-1/2, 1/2] and weights summing to 1."""
    g, w = np.polynomial.legendre.leggauss(n)
    return 0.5*g, 0.5*w


# ----------------------------------------------------------------------------
# Voxelised shapes
# ----------------------------------------------------------------------------
def voxelize_circle(C, shape, d_pix=1.0, rho=1.0, n_quad=16):
    """
    Return an image of a circle: rho times the area fraction inside it.

    Parameters
    ----------
    C : (3,) array_like
        Circle [x0, y0, r] [length].
    shape : (nx, ny) tuple of int
        Image shape; the image is centred on the origin.
    d_pix : float, optional
        Pixel size [length]. Default is 1.
    rho : float, optional
        Value inside the circle. Default is 1.
    n_quad : int, optional
        Gauss-Legendre nodes across each pixel in x (y is exact). Default
        is 16.

    Returns
    -------
    img : (nx, ny) ndarray
        float32 image.
    """
    x0, y0, r = C
    nx, ny = shape
    x_bnd_arr = d_pix*(np.arange(nx + 1) - nx/2) - x0
    y_bnd_arr = d_pix*(np.arange(ny + 1) - ny/2) - y0
    g, w = _gauss(n_quad)
    x_q = 0.5*(x_bnd_arr[:-1] + x_bnd_arr[1:])[:, None] + d_pix*g
    h2 = r*r - x_q**2
    h = np.sqrt(np.clip(h2, 0, None))
    ov = np.clip(np.minimum(y_bnd_arr[None, None, 1:], h[:, :, None])
                 - np.maximum(y_bnd_arr[None, None, :-1], -h[:, :, None]),
                 0, None)
    ov *= (h2 > 0)[:, :, None]
    frac = np.einsum('xqy,q->xy', ov, w)/d_pix
    return (rho*frac).astype(np.float32)


def voxelize_sphere(S, shape, d_pix=1.0, rho=1.0, n_quad=8, approx=False):
    """
    Return a volume of a sphere: rho times the voxel fraction inside it.

    Parameters
    ----------
    S : (4,) array_like
        Sphere [x0, y0, z0, r] [length].
    shape : (nx, ny, nz) tuple of int
        Volume shape; the volume is centred on the origin.
    d_pix : float, optional
        Voxel size [length]. Default is 1.
    rho : float, optional
        Value inside the sphere. Default is 1.
    n_quad : int, optional
        Gauss-Legendre nodes per axis in x and y for voxels on the surface
        (z overlap is exact). Default is 8, which gives about 1e-4 relative
        accuracy (the integrand has a square-root edge).
    approx : bool, optional
        Use a fast linear ramp of the signed distance over half a voxel
        diagonal instead. Default is False.

    Returns
    -------
    img : (nx, ny, nz) ndarray
        float32 volume.
    """
    x0, y0, z0, r = S
    nx, ny, nz = shape

    if approx:
        x = d_pix*(np.arange(nx)[:, None, None] + 0.5 - nx/2) - x0
        y = d_pix*(np.arange(ny)[None, :, None] + 0.5 - ny/2) - y0
        z = d_pix*(np.arange(nz)[None, None, :] + 0.5 - nz/2) - z0
        dist = np.sqrt(x*x + y*y + z*z) - r
        ramp = d_pix*np.sqrt(3)/2
        return (rho*np.clip(0.5 - dist/ramp, 0, 1)).astype(np.float32)

    def bounds(n, c):
        b = d_pix*(np.arange(n + 1) - n/2) - c
        return b[:-1], b[1:]

    x_l, x_r = bounds(nx, x0)
    y_l, y_r = bounds(ny, y0)
    z_l, z_r = bounds(nz, z0)
    XL, YL, ZL = np.meshgrid(x_l, y_l, z_l, indexing='ij')
    XR, YR, ZR = np.meshgrid(x_r, y_r, z_r, indexing='ij')

    def nearest(lo, hi):
        return np.clip(0.0, lo, hi)

    def farthest(lo, hi):
        return np.maximum(np.abs(lo), np.abs(hi))

    d_min = np.sqrt(nearest(XL, XR)**2 + nearest(YL, YR)**2
                    + nearest(ZL, ZR)**2)
    d_max = np.sqrt(farthest(XL, XR)**2 + farthest(YL, YR)**2
                    + farthest(ZL, ZR)**2)

    frac = np.zeros((nx, ny, nz))
    frac[d_max <= r] = 1.0
    edge = (d_min < r) & (d_max > r)
    if edge.any():
        g, w = _gauss(n_quad)
        x_q = (0.5*(XL[edge] + XR[edge]))[:, None] + d_pix*g
        y_q = (0.5*(YL[edge] + YR[edge]))[:, None] + d_pix*g
        h2 = r*r - x_q[:, :, None]**2 - y_q[:, None, :]**2
        h = np.sqrt(np.clip(h2, 0, None))
        z_lo = np.maximum(ZL[edge][:, None, None], -h)
        z_hi = np.minimum(ZR[edge][:, None, None], h)
        ov = np.clip(z_hi - z_lo, 0, None)*(h2 > 0)
        frac[edge] = np.einsum('bij,i,j->b', ov, w, w)/d_pix
    return (rho*frac).astype(np.float32)


@njit(cache=True)
def _clip_square_area(x0, x1, y0, y1, a_arr, b_arr, c_arr):
    """Return the area of [x0, x1] x [y0, y1] inside a*x + b*y <= c for all
    half-planes (Sutherland-Hodgman clipping, then the shoelace formula)."""
    n_hp = a_arr.size
    cap = 4 + n_hp
    px = np.empty(cap)
    py = np.empty(cap)
    qx = np.empty(cap)
    qy = np.empty(cap)
    px[0], py[0] = x0, y0
    px[1], py[1] = x1, y0
    px[2], py[2] = x1, y1
    px[3], py[3] = x0, y1
    n = 4
    for k in range(n_hp):
        a, b, c = a_arr[k], b_arr[k], c_arr[k]
        m = 0
        for i in range(n):
            j = (i + 1) % n
            fi = a*px[i] + b*py[i] - c
            fj = a*px[j] + b*py[j] - c
            if fi <= 0.0:
                qx[m], qy[m] = px[i], py[i]
                m += 1
            if (fi < 0.0 < fj) or (fj < 0.0 < fi):
                t = fi/(fi - fj)
                qx[m] = px[i] + t*(px[j] - px[i])
                qy[m] = py[i] + t*(py[j] - py[i])
                m += 1
        n = m
        if n < 3:
            return 0.0
        for i in range(n):
            px[i], py[i] = qx[i], qy[i]
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += px[i]*py[j] - px[j]*py[i]
    return 0.5*abs(area)


@njit(cache=True)
def _section_area(P, z, x0, x1, y0, y1, a_arr, b_arr, c_arr):
    """Return the area of [x0, x1] x [y0, y1] inside the cross-section of
    the polyhedron at height z."""
    n_hp = 0
    for k in range(P.shape[0]):
        c = P[k, 3] - P[k, 2]*z
        if P[k, 0] == 0.0 and P[k, 1] == 0.0:
            if c < 0.0:
                return 0.0
            continue
        a_arr[n_hp] = P[k, 0]
        b_arr[n_hp] = P[k, 1]
        c_arr[n_hp] = c
        n_hp += 1
    return _clip_square_area(x0, x1, y0, y1, a_arr[:n_hp], b_arr[:n_hp],
                             c_arr[:n_hp])


@njit(cache=True)
def _voxelize_polyhedron(P, x_bnd, y_bnd, z_bnd, z_vert, g, w, frac):
    """
    frac[ix, iy, iz] = fraction of each voxel inside the polyhedron.

    Voxels with all eight corners inside are 1, those with all corners
    outside one plane 0. In the others the area of each cross-section
    inside the voxel's column is piecewise quadratic in z, with breaks
    where a plane passes a column edge, a polyhedron edge crosses a column
    face, or at a vertex height; each piece gets the Gauss nodes g, w,
    which are exact for quadratics when g has 2 or more nodes.
    """
    nx = x_bnd.size - 1
    ny = y_bnd.size - 1
    nz = z_bnd.size - 1
    n_pl = P.shape[0]
    a_arr = np.empty(n_pl)
    b_arr = np.empty(n_pl)
    c_arr = np.empty(n_pl)
    brk = np.empty(z_vert.size + 4*n_pl + 2*n_pl*n_pl + 2)
    for ix in range(nx):
        x0, x1 = x_bnd[ix], x_bnd[ix + 1]
        for iy in range(ny):
            y0, y1 = y_bnd[iy], y_bnd[iy + 1]
            for iz in range(nz):
                z0, z1 = z_bnd[iz], z_bnd[iz + 1]
                inside = True
                outside = False
                for k in range(n_pl):
                    f_min = 1e300
                    f_max = -1e300
                    for cx in (x0, x1):
                        for cy in (y0, y1):
                            for cz in (z0, z1):
                                f = (P[k, 0]*cx + P[k, 1]*cy + P[k, 2]*cz
                                     - P[k, 3])
                                f_min = min(f_min, f)
                                f_max = max(f_max, f)
                    if f_min >= 0.0:
                        outside = True
                        break
                    if f_max > 0.0:
                        inside = False
                if outside:
                    continue
                if inside:
                    frac[ix, iy, iz] = 1.0
                    continue
                # Break points inside (z0, z1)
                n_b = 0
                brk[n_b] = z0
                n_b += 1
                for zv in z_vert:
                    if z0 < zv < z1:
                        brk[n_b] = zv
                        n_b += 1
                for k in range(n_pl):
                    if P[k, 2] == 0.0:
                        continue
                    for cx in (x0, x1):
                        for cy in (y0, y1):
                            zb = (P[k, 3] - P[k, 0]*cx - P[k, 1]*cy)/P[k, 2]
                            if z0 < zb < z1:
                                brk[n_b] = zb
                                n_b += 1
                for k in range(n_pl):
                    for m in range(k + 1, n_pl):
                        # Edge of planes k, m crossing x = cx: solve for z
                        det_x = P[k, 1]*P[m, 2] - P[m, 1]*P[k, 2]
                        det_y = P[k, 0]*P[m, 2] - P[m, 0]*P[k, 2]
                        for cx in (x0, x1):
                            if det_x != 0.0:
                                rk = P[k, 3] - P[k, 0]*cx
                                rm = P[m, 3] - P[m, 0]*cx
                                zb = (P[k, 1]*rm - P[m, 1]*rk)/det_x
                                if z0 < zb < z1:
                                    brk[n_b] = zb
                                    n_b += 1
                        for cy in (y0, y1):
                            if det_y != 0.0:
                                rk = P[k, 3] - P[k, 1]*cy
                                rm = P[m, 3] - P[m, 1]*cy
                                zb = (P[k, 0]*rm - P[m, 0]*rk)/det_y
                                if z0 < zb < z1:
                                    brk[n_b] = zb
                                    n_b += 1
                brk[n_b] = z1
                n_b += 1
                b_sorted = np.sort(brk[:n_b])
                acc = 0.0
                for e in range(n_b - 1):
                    h = b_sorted[e + 1] - b_sorted[e]
                    if h <= 0.0:
                        continue
                    for q in range(g.size):
                        z = b_sorted[e] + (0.5 + g[q])*h
                        acc += w[q]*h*_section_area(P, z, x0, x1, y0, y1,
                                                    a_arr, b_arr, c_arr)
                frac[ix, iy, iz] = acc/((x1 - x0)*(y1 - y0)*(z1 - z0))


def voxelize_polyhedron(P, shape, d_pix=1.0, rho=1.0, n_quad=3):
    """
    Return a volume of a convex polyhedron: rho times the voxel fraction
    inside it.

    Parameters
    ----------
    P : (n_pl, 4) array_like
        Planes [n, d] with the inside n.x <= d [length].
    shape : (nx, ny, nz) tuple of int
        Volume shape; the volume is centred on the origin.
    d_pix : float, optional
        Voxel size [length]. Default is 1.
    rho : float, optional
        Value inside the polyhedron. Default is 1.
    n_quad : int, optional
        Gauss-Legendre nodes per smooth piece in z of a surface voxel.
        Each node's cross-section is clipped exactly against the voxel
        column, and the area is quadratic in z between break points, so
        any n_quad >= 2 is exact up to rounding. Default is 3.

    Returns
    -------
    img : (nx, ny, nz) ndarray
        float32 volume.
    """
    P = np.ascontiguousarray(np.asarray(P, dtype=float).reshape(-1, 4))
    nx, ny, nz = shape
    x_bnd = d_pix*(np.arange(nx + 1) - nx/2)
    y_bnd = d_pix*(np.arange(ny + 1) - ny/2)
    z_bnd = d_pix*(np.arange(nz + 1) - nz/2)
    g, w = _gauss(n_quad)
    frac = np.zeros((nx, ny, nz))
    from vir.proj.analytic_sino import polyhedron_vertices
    z_vert = np.unique(polyhedron_vertices(P)[:, 2])
    _voxelize_polyhedron(P, x_bnd, y_bnd, z_bnd, z_vert, g, w, frac)
    return (rho*frac).astype(np.float32)


def voxelize_spheres(spheres, shape, d_pix=1.0, n_quad=8, approx=False):
    """
    Return a volume holding the sum of the spheres in a table.

    Parameters
    ----------
    spheres : (n_s, 5) array_like
        [x, y, z, r, value] per sphere [length].
    shape : (nx, ny, nz) tuple of int
        Volume shape; the volume is centred on the origin.
    d_pix, n_quad, approx : optional
        As in voxelize_sphere.

    Returns
    -------
    img : (nx, ny, nz) ndarray
        float32 volume.
    """
    img = np.zeros(shape, dtype=np.float32)
    for row in format_spheres(spheres):
        img += voxelize_sphere(row[:4], shape, d_pix, row[4], n_quad, approx)
    return img


# ----------------------------------------------------------------------------
# Triangle meshes
# ----------------------------------------------------------------------------
def mesh_volume(tri):
    """Return the signed volume of a closed triangle mesh (> 0 if outward)."""
    tri = np.asarray(tri, dtype=float)
    return float(np.einsum("ij,ij->i", tri[:, 0],
                           np.cross(tri[:, 1], tri[:, 2])).sum()/6.0)


@njit
def _mesh_hits(tri, xs, ys, count_only, col, zh, sgn):
    """Crossings of vertical lines (xs[i], ys[j]) with the triangles."""
    nys = ys.size
    n = 0
    for t in range(tri.shape[0]):
        ax, ay, az = tri[t, 0, 0], tri[t, 0, 1], tri[t, 0, 2]
        bx, by, bz = tri[t, 1, 0], tri[t, 1, 1], tri[t, 1, 2]
        cx, cy, cz = tri[t, 2, 0], tri[t, 2, 1], tri[t, 2, 2]
        area = (bx - ax)*(cy - ay) - (cx - ax)*(by - ay)   # 2 x xy area
        if area == 0.0:
            continue                                       # vertical face
        s = -1 if area > 0 else 1        # face up (n_z > 0): leaving
        x0 = min(ax, bx, cx)
        x1 = max(ax, bx, cx)
        y0 = min(ay, by, cy)
        y1 = max(ay, by, cy)
        i0 = np.searchsorted(xs, x0)
        i1 = np.searchsorted(xs, x1, side="right")
        j0 = np.searchsorted(ys, y0)
        j1 = np.searchsorted(ys, y1, side="right")
        inv = 1.0/area
        for i in range(i0, i1):
            px = xs[i]
            for j in range(j0, j1):
                py = ys[j]
                w0 = ((bx - px)*(cy - py) - (cx - px)*(by - py))*inv
                w1 = ((cx - px)*(ay - py) - (ax - px)*(cy - py))*inv
                w2 = 1.0 - w0 - w1
                if w0 < 0.0 or w1 < 0.0 or w2 < 0.0:
                    continue
                if not count_only:
                    col[n] = i*nys + j
                    zh[n] = w0*az + w1*bz + w2*cz
                    sgn[n] = s
                n += 1
    return n


@njit
def _mesh_fill(col, zh, sgn, nys, n_sub, z_bnd, frac):
    """Add the inside intervals of each sorted column to the voxel
    fractions."""
    nz = z_bnd.size - 1
    d_z = z_bnd[1] - z_bnd[0]
    w = 1.0/(n_sub*n_sub*d_z)
    k = 0
    n = col.size
    while k < n:
        c = col[k]
        ix = (c//nys)//n_sub
        iy = (c % nys)//n_sub
        wind = 0
        z_in = 0.0
        while k < n and col[k] == c:
            wind_new = wind + sgn[k]
            if wind <= 0 < wind_new:
                z_in = zh[k]
            elif wind > 0 >= wind_new:
                z0 = max(z_in, z_bnd[0])
                z1 = min(zh[k], z_bnd[nz])
                if z1 > z0:
                    iz0 = min(int((z0 - z_bnd[0])/d_z), nz - 1)
                    iz1 = min(int((z1 - z_bnd[0])/d_z), nz - 1)
                    for iz in range(iz0, iz1 + 1):
                        a = max(z0, z_bnd[iz])
                        b = min(z1, z_bnd[iz + 1])
                        if b > a:
                            frac[ix, iy, iz] += (b - a)*w
            wind = wind_new
            k += 1


def voxelize_mesh(tri, shape, d_pix=1.0, rho=1.0, n_sub=4):
    """
    Return a volume of a closed triangle mesh: rho times the voxel fraction
    inside it.

    Each voxel column is sampled by n_sub x n_sub vertical lines; along each
    line the inside intervals (non-zero winding number) are found exactly
    and integrated over the voxels, so the result is exact in z and a
    midpoint rule in x and y.

    Parameters
    ----------
    tri : (n_tri, 3, 3) array_like
        Closed mesh, vertices [length] (e.g. vos.read_stl). Orientation is
        taken from the sign of the volume, so inward-facing meshes work.
        Several closed bodies may be given together.
    shape : (nx, ny, nz) tuple of int
        Volume shape; the volume is centred on the origin.
    d_pix : float, optional
        Voxel size [length]. Default is 1.
    rho : float, optional
        Value inside. Default is 1.
    n_sub : int, optional
        Sample lines per voxel edge in x and y. Default is 4.

    Returns
    -------
    img : (nx, ny, nz) ndarray
        float32 volume.

    Notes
    -----
    The sample lines are offset by a tiny irrational fraction of the voxel
    so that they do not pass exactly through mesh edges or vertices on a
    regular grid. Where bodies overlap the winding number is > 1 and the
    overlap counts once.
    """
    tri = np.ascontiguousarray(np.asarray(tri, dtype=float).reshape(-1, 3, 3))
    if mesh_volume(tri) < 0:
        tri = np.ascontiguousarray(tri[:, ::-1])           # make outward
    nx, ny, nz = shape
    off = 1e-7*np.array([np.sqrt(2.0), np.sqrt(3.0)])
    xs = d_pix*((np.arange(nx*n_sub) + 0.5 + off[0])/n_sub - nx/2)
    ys = d_pix*((np.arange(ny*n_sub) + 0.5 + off[1])/n_sub - ny/2)
    z_bnd = d_pix*(np.arange(nz + 1) - nz/2)
    empty_i = np.zeros(0, np.int64)
    empty_f = np.zeros(0)
    empty_s = np.zeros(0, np.int8)
    n = _mesh_hits(tri, xs, ys, True, empty_i, empty_f, empty_s)
    col = np.empty(n, np.int64)
    zh = np.empty(n)
    sgn = np.empty(n, np.int8)
    _mesh_hits(tri, xs, ys, False, col, zh, sgn)
    order = np.lexsort((zh, col))
    frac = np.zeros((nx, ny, nz))
    _mesh_fill(col[order], zh[order], sgn[order], ys.size, n_sub, z_bnd, frac)
    return (rho*frac).astype(np.float32)


# ----------------------------------------------------------------------------
# Sphere tables
# ----------------------------------------------------------------------------
def format_spheres(spheres):
    """
    Return a sphere table as a float (n_s, 5) array.

    Parameters
    ----------
    spheres : (5,) or (n_s, 5) array_like
        [x, y, z, r, value] per sphere.

    Returns
    -------
    (n_s, 5) ndarray
        A copy.

    Raises
    ------
    ValueError
        If the last axis is not 5 long.
    """
    spheres = np.array(spheres, dtype=float, copy=True, ndmin=2)
    if spheres.ndim != 2 or spheres.shape[-1] != 5:
        raise ValueError(f"spheres shape {spheres.shape}: expected (n_s, 5)")
    return spheres


class Phantom:
    """
    A phantom made of spheres.

    Parameters
    ----------
    spheres : (n_s, 5) array_like, optional
        [x, y, z, r, value] per sphere [length]. Default is none.

    Attributes
    ----------
    spheres : (n_s, 5) ndarray
        The sphere table.
    n_s : int
        Number of spheres.
    """

    def __init__(self, spheres=None):
        self.update(np.empty((0, 5)) if spheres is None else spheres)

    def update(self, spheres):
        """Replace the sphere table."""
        self.spheres = format_spheres(spheres)
        self.n_s = self.spheres.shape[0]

    def extent(self):
        """
        Return the bounding box of the spheres.

        Returns
        -------
        lo, hi : (3,) ndarray
            Smallest and largest x, y, z covered [length].
        """
        xyz, r = self.spheres[:, :3], self.spheres[:, 3:4]
        return (xyz - r).min(axis=0), (xyz + r).max(axis=0)

    def min_detector(self, d_det, pow2=True):
        """
        Return the detector size that covers the phantom from any angle.

        Parameters
        ----------
        d_det : float or (2,) array_like
            Bin size along u and v [length].
        pow2 : bool, optional
            Round up to powers of 2. Default is True.

        Returns
        -------
        (2,) int ndarray
            (nu, nv): the larger of the x and y extents over du, and the z
            extent over dv.
        """
        du, dv = np.broadcast_to(np.asarray(d_det, dtype=float), (2,))
        lo, hi = self.extent()
        size = hi - lo
        nu = np.ceil(np.max(size[:2])/du)
        nv = np.ceil(size[2]/dv)
        if pow2:
            nu, nv = 2**np.ceil(np.log2(nu)), 2**np.ceil(np.log2(nv))
        return np.array((nu, nv), dtype=int)

    def voxelize(self, shape, d_pix=1.0, n_quad=8, approx=False):
        """Return the phantom voxelised (see voxelize_spheres)."""
        return voxelize_spheres(self.spheres, shape, d_pix, n_quad, approx)
