"""
Phantoms: exact voxelised circles and spheres (partial-volume fractions)
and sums of spheres from a table.

Variables
---------
Stems and affixes follow the package variable library (shape, d_pix, rho,
S, C). Symbols used only here:

    C                 (3,)        circle [x0, y0, r] [length]
    S                 (4,)        sphere [x0, y0, z0, r] [length]
    spheres           (n_s, 5)    sphere table [x, y, z, r, value]
    n_quad            int         Gauss-Legendre nodes per axis

Conventions
-----------
Volumes are img[ix, iy, iz] centred on the origin, the grid of vir.proj.
Binary (inside or not) masks are in vir.image.masks.
"""

import numpy as np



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
