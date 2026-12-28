"""
Point-spread functions: Gaussian and Lorentzian models and images,
Gaussian and ellipsoid fits, impulse moments and centroids, and PSF
estimation from a sharp and a blurred image.

Variables
---------
Stems and affixes follow the package variable library (img, shape,
d_pix, n, x_arr). Symbols used only here:

    imp               ndarray   an impulse (image of a point source)
    mu, sigma         float     mean and standard deviation, per axis
    a                 float     amplitude (peak value); None normalises
                                the function to unit integral
    theta             float     angle of the first axis of a 2-D
                                Gaussian from +x [rad]
    angs              (3,)      Euler angles (xyz) of a 3-D Gaussian
                                [rad]
    gamma             float     FWHM of a Lorentzian [length]
    eps               float     relative tail value where a kernel is
                                cut
    coef              (10,)     ellipsoid polynomial coefficients A..J

Conventions
-----------
Images are img[ix, iy(, iz)] (meshgrid indexing='ij'). Model functions
take the coordinates first and scalar parameters after, so they can be
passed to scipy.optimize.curve_fit; the *_image functions sample them on
a pixel grid centred on 0 with unit spacing.
"""

import numpy as np
from scipy import ndimage
from scipy.optimize import curve_fit
from scipy.spatial.transform import Rotation

from vir.core import censpace
from vir.image.masks import mask_outside_circle


# ----------------------------------------------------------------------------
# Gaussian models (for curve_fit)
# ----------------------------------------------------------------------------
def gaussian_1d(x, mu, sigma, a):
    """Return a*exp(-(x - mu)^2/(2 sigma^2))."""
    return a*np.exp(-(x - mu)**2/(2*sigma**2))


def gaussian_2d(xy, x_mu, y_mu, x_sigma, y_sigma, theta, a):
    """
    Return a 2-D Gaussian whose axes are turned by theta.

    Parameters
    ----------
    xy : (2, ...) array_like
        x and y coordinates.
    x_mu, y_mu : float
        Centre.
    x_sigma, y_sigma : float
        Standard deviations along the Gaussian's own axes.
    theta : float
        Angle of the x_sigma axis from +x [rad].
    a : float
        Peak value.

    Returns
    -------
    ndarray
        Values at xy (shape of xy[0]).
    """
    v = np.stack(xy, axis=-1) - np.array([x_mu, y_mu])
    R = Rotation.from_euler('z', theta).as_matrix()[:2, :2]
    icov = R @ np.diag(1.0/np.array([x_sigma, y_sigma])**2) @ R.T
    return a*np.exp(-0.5*np.sum((v @ icov)*v, axis=-1))


def gaussian_3d(xyz, x_mu, y_mu, z_mu, x_sigma, y_sigma, z_sigma, ang_x,
                ang_y, ang_z, a):
    """
    Return a 3-D Gaussian whose axes are turned by Euler angles (xyz).

    Parameters
    ----------
    xyz : (3, ...) array_like
        x, y and z coordinates.
    x_mu, y_mu, z_mu : float
        Centre.
    x_sigma, y_sigma, z_sigma : float
        Standard deviations along the Gaussian's own axes.
    ang_x, ang_y, ang_z : float
        Euler angles, sequence 'xyz' [rad].
    a : float
        Peak value.

    Returns
    -------
    ndarray
        Values at xyz (shape of xyz[0]).
    """
    v = np.stack(xyz, axis=-1) - np.array([x_mu, y_mu, z_mu])
    R = Rotation.from_euler('xyz', [ang_x, ang_y, ang_z]).as_matrix()
    icov = R @ np.diag(1.0/np.array([x_sigma, y_sigma, z_sigma])**2) @ R.T
    return a*np.exp(-0.5*np.sum((v @ icov)*v, axis=-1))


def gaussian_2d_ortho(xy, x_mu, y_mu, x_sigma, y_sigma, a):
    """Return a 2-D Gaussian with axes along x and y."""
    x, y = xy
    return a*np.exp(-(x - x_mu)**2/(2*x_sigma**2)
                    - (y - y_mu)**2/(2*y_sigma**2))


def gaussian_3d_ortho(xyz, x_mu, y_mu, z_mu, x_sigma, y_sigma, z_sigma, a):
    """Return a 3-D Gaussian with axes along x, y and z."""
    x, y, z = xyz
    return a*np.exp(-(x - x_mu)**2/(2*x_sigma**2)
                    - (y - y_mu)**2/(2*y_sigma**2)
                    - (z - z_mu)**2/(2*z_sigma**2))


# ----------------------------------------------------------------------------
# Gaussian images
# ----------------------------------------------------------------------------
def gaussian_image_1d(n=128, mu=0.0, sigma=5.0, a=None):
    """
    Return a 1-D Gaussian sampled at n unit-spaced points centred on 0.

    Parameters
    ----------
    n : int, optional
        Number of samples. Default is 128.
    mu, sigma : float, optional
        Mean and standard deviation [samples]. Default 0 and 5.
    a : float, optional
        Peak value. Default normalises the continuous function.

    Returns
    -------
    (n,) ndarray
    """
    if a is None:
        a = 1.0/(sigma*np.sqrt(2*np.pi))
    return gaussian_1d(censpace(n), mu, sigma, a)


def gaussian_image_2d(shape=(128, 128), mu=(0.0, 0.0), sigma=(5.0, 5.0),
                      theta=0.0, a=None):
    """
    Return a 2-D Gaussian on a unit pixel grid centred on 0.

    Parameters
    ----------
    shape : (2,) tuple of int, optional
        (nx, ny). Default is (128, 128).
    mu, sigma : (2,) array_like, optional
        Centre and standard deviations [pixels].
    theta : float, optional
        Angle of the first axis from +x [rad]. Default is 0.
    a : float, optional
        Peak value. Default normalises the continuous function.

    Returns
    -------
    img : (nx, ny) ndarray
    """
    if a is None:
        a = 1.0/(sigma[0]*sigma[1]*2*np.pi)
    x, y = np.meshgrid(censpace(shape[0]), censpace(shape[1]),
                       indexing='ij')
    return gaussian_2d((x, y), *mu, *sigma, theta, a)


def gaussian_image_3d(shape=(128, 128, 128), mu=(0.0, 0.0, 0.0),
                      sigma=(5.0, 5.0, 5.0), angs=(0.0, 0.0, 0.0), a=None):
    """
    Return a 3-D Gaussian on a unit voxel grid centred on 0.

    Parameters
    ----------
    shape : (3,) tuple of int, optional
        (nx, ny, nz). Default is (128, 128, 128).
    mu, sigma : (3,) array_like, optional
        Centre and standard deviations [voxels].
    angs : (3,) array_like, optional
        Euler angles 'xyz' [rad]. Default is 0.
    a : float, optional
        Peak value. Default normalises the continuous function.

    Returns
    -------
    img : (nx, ny, nz) ndarray
    """
    if a is None:
        a = 1.0/(np.prod(sigma)*(2*np.pi)**1.5)
    x, y, z = np.meshgrid(censpace(shape[0]), censpace(shape[1]),
                          censpace(shape[2]), indexing='ij')
    return gaussian_3d((x, y, z), *mu, *sigma, *angs, a)


# ----------------------------------------------------------------------------
# Impulse statistics and Gaussian fits
# ----------------------------------------------------------------------------
def impulse_moments(imp):
    """
    Return rough Gaussian parameters of an impulse: centre of mass, RMS
    width of the profile through it along each axis, and peak value.

    Parameters
    ----------
    imp : 1-D to 3-D array_like
        Impulse on a unit grid.

    Returns
    -------
    com : tuple of float
        Centre of mass [index].
    sigma : tuple of float
        RMS width per axis [index].
    a : float
        Maximum value.
    """
    imp = np.asarray(imp, dtype=float)
    com = ndimage.center_of_mass(imp)
    ic = tuple(int(c) for c in com)
    sigma = ()
    for ax in range(imp.ndim):
        idx = list(ic)
        idx[ax] = slice(None)
        prof = imp[tuple(idx)]
        dev2 = (np.arange(prof.size) - com[ax])**2
        sigma += (np.sqrt(np.abs(dev2*prof).sum()/prof.sum()),)
    return com, sigma, imp.max()


def centroid(img, d_pix=1.0, center=True):
    """
    Return the centroid of an array along each axis.

    Parameters
    ----------
    img : array_like
        Weights.
    d_pix : float or (ndim,) array_like, optional
        Pixel size per axis. Default is 1.
    center : bool, optional
        Measure from the array centre (True, default) or from its first
        edge.

    Returns
    -------
    float or tuple of float
        Centroid [length]; a float for 1-D input.

    Raises
    ------
    ValueError
        If d_pix has the wrong length.
    """
    img = np.asarray(img, dtype=float)
    d_pix = np.asarray(d_pix, dtype=float)
    if d_pix.size == 1:
        d_pix = np.repeat(d_pix, img.ndim)
    if d_pix.size != img.ndim:
        raise ValueError(f"d_pix has {d_pix.size} values for a "
                         f"{img.ndim}-D array")
    out = ()
    for ax, n in enumerate(img.shape):
        pos = d_pix[ax]*(np.arange(n) + 0.5)
        if center:
            pos = pos - d_pix[ax]*n/2.0
        others = tuple(i for i in range(img.ndim) if i != ax)
        out += (np.average(pos, weights=img.sum(axis=others)),)
    return out[0] if img.ndim == 1 else out


def fit_gaussian_2d(x_arr, y_arr, imp):
    """
    Fit gaussian_2d to an impulse.

    Use with: simulated, noiseless impulses. The model has no background
    term and the covariance treats every element as independent; for a
    feature in a real reconstruction use
    vir.image.resolution.fit_feature_gaussian.

    Parameters
    ----------
    x_arr, y_arr : (nx,), (ny,) array_like
        Pixel coordinates.
    imp : (nx, ny) array_like
        Impulse, imp[ix, iy].

    Returns
    -------
    params : (6,) ndarray
        x_mu, y_mu, x_sigma, y_sigma, theta, a.
    cov : (6, 6) ndarray
        Covariance from curve_fit.
    """
    x_arr = np.asarray(x_arr, dtype=float)
    y_arr = np.asarray(y_arr, dtype=float)
    imp = np.asarray(imp, dtype=float)
    (cx, cy), (sx, sy), a = impulse_moments(imp)
    dx = abs(x_arr[1] - x_arr[0]) if x_arr.size > 1 else 1.0
    dy = abs(y_arr[1] - y_arr[0]) if y_arr.size > 1 else 1.0
    p0 = [x_arr[int(cx)], y_arr[int(cy)], sx*dx, sy*dy, 0.0, a]
    x, y = np.meshgrid(x_arr, y_arr, indexing='ij')
    return curve_fit(gaussian_2d, np.array((x.ravel(), y.ravel())),
                     imp.ravel(), p0=p0)


def fit_gaussian_3d(x_arr, y_arr, z_arr, imp):
    """
    Fit gaussian_3d to an impulse.

    Use with: simulated, noiseless impulses. The model has no background
    term and the covariance treats every element as independent; for a
    feature in a real reconstruction use
    vir.image.resolution.fit_feature_gaussian.

    Parameters
    ----------
    x_arr, y_arr, z_arr : (nx,), (ny,), (nz,) array_like
        Voxel coordinates.
    imp : (nx, ny, nz) array_like
        Impulse, imp[ix, iy, iz].

    Returns
    -------
    params : (10,) ndarray
        x_mu, y_mu, z_mu, x_sigma, y_sigma, z_sigma, ang_x, ang_y, ang_z, a.
    cov : (10, 10) ndarray
        Covariance from curve_fit.
    """
    arrs = [np.asarray(v, dtype=float) for v in (x_arr, y_arr, z_arr)]
    imp = np.asarray(imp, dtype=float)
    com, sig, a = impulse_moments(imp)
    d = [abs(v[1] - v[0]) if v.size > 1 else 1.0 for v in arrs]
    p0 = ([v[int(c)] for v, c in zip(arrs, com)]
          + [s*di for s, di in zip(sig, d)] + [0.0, 0.0, 0.0, a])
    grid = np.meshgrid(*arrs, indexing='ij')
    return curve_fit(gaussian_3d, np.array([g.ravel() for g in grid]),
                     imp.ravel(), p0=p0)


# ----------------------------------------------------------------------------
# Lorentzian kernel and PSF estimation
# ----------------------------------------------------------------------------
def lorentzian_psf(gamma, d_pix=1.0, ndim=1, eps=1e-3):
    """
    Return a normalised Lorentzian (Cauchy) kernel.

    Parameters
    ----------
    gamma : float
        FWHM [length].
    d_pix : float or (2,) array_like, optional
        Sample spacing [length]; two values for x and y. Default is 1.
    ndim : {1, 2}, optional
        Dimensions. Default is 1.
    eps : float, optional
        The kernel reaches out to where the function has fallen to eps
        times its peak. Default is 1e-3.

    Returns
    -------
    psf : (n,) or (nx, ny) ndarray
        Odd-sized kernel summing to 1.

    Raises
    ------
    ValueError
        If ndim is not 1 or 2.
    """
    half = 0.5*gamma
    r_max = np.sqrt(half**2*(1.0/eps - 1.0))
    d_pix = np.asarray(d_pix, dtype=float)
    if ndim == 1:
        n = 2*int(np.ceil(r_max/float(d_pix))) + 1
        x = censpace(n, float(d_pix))
        r2 = x**2
    elif ndim == 2:
        dx, dy = np.repeat(d_pix, 2) if d_pix.size == 1 else d_pix
        x = censpace(2*int(np.ceil(r_max/dx)) + 1, dx)
        y = censpace(2*int(np.ceil(r_max/dy)) + 1, dy)
        r2 = x[:, None]**2 + y[None, :]**2
    else:
        raise ValueError(f"ndim = {ndim}: must be 1 or 2")
    psf = half/np.pi/(r2 + half**2)
    return psf/psf.sum()


def estimate_psf(img_sharp, img_blur, r_mask=None, kernel_shape=None):
    """
    Return the PSF that blurs one image into another, by Fourier
    division.

    Parameters
    ----------
    img_sharp, img_blur : (nx, ny) array_like
        Image before and after blurring.
    r_mask : float, optional
        Keep only spatial frequencies within this radius [frequency bins]
        of zero frequency. Default keeps all.
    kernel_shape : (2,) tuple of int, optional
        Crop the PSF to this shape about its centre (index n//2 after
        the shift). Default returns the full image.

    Returns
    -------
    psf : ndarray
        Real part of the estimated PSF, centred.
    """
    ft_sharp = np.fft.fftshift(np.fft.fft2(img_sharp))
    ft_blur = np.fft.fftshift(np.fft.fft2(img_blur))
    ft_psf = ft_blur/ft_sharp
    nx, ny = ft_psf.shape
    if r_mask is not None:
        # after fftshift zero frequency is at index n//2
        ft_psf = mask_outside_circle(ft_psf, r_mask, (nx//2, ny//2))
    psf = np.real(np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(ft_psf))))
    if kernel_shape is None:
        return psf
    k0 = nx//2 - kernel_shape[0]//2
    k1 = ny//2 - kernel_shape[1]//2
    return psf[k0:k0 + kernel_shape[0], k1:k1 + kernel_shape[1]]


# ----------------------------------------------------------------------------
# Ellipsoid fit
# ----------------------------------------------------------------------------
def fit_ellipsoid(x, y, z):
    """
    Return the least-squares quadric through points on an ellipsoid.

    Parameters
    ----------
    x, y, z : (n,) array_like
        Points.

    Returns
    -------
    coef : (10,) ndarray
        A..J of A x^2 + B y^2 + C z^2 + D xy + E xz + F yz + G x + H y +
        I z + J = 0, with J = -1.
    """
    x, y, z = (np.asarray(v, dtype=float) for v in (x, y, z))
    M = np.column_stack((x*x, y*y, z*z, x*y, x*z, y*z, x, y, z))
    sol = np.linalg.lstsq(M, np.ones_like(x), rcond=None)[0]
    return np.append(sol, -1.0)


def ellipsoid_params(coef):
    """
    Return the centre, semi-axes and orientation of a quadric ellipsoid.

    Parameters
    ----------
    coef : (10,) array_like
        From fit_ellipsoid.

    Returns
    -------
    center : (3,) ndarray
    axes : (3,) ndarray
        Semi-axis lengths.
    R : (3, 3) ndarray
        Rows are the axis directions (inverse of the eigenvector matrix).

    Notes
    -----
    Bartoni, "Multi-dimensional ellipsoidal fitting", SMU-HEP-10-14,
    eq. 20, for the centre.
    """
    v = np.asarray(coef, dtype=float)
    Q = np.array([[v[0], v[3]/2, v[4]/2, v[6]/2],
                  [v[3]/2, v[1], v[5]/2, v[7]/2],
                  [v[4]/2, v[5]/2, v[2], v[8]/2],
                  [v[6]/2, v[7]/2, v[8]/2, v[9]]])
    center = -np.linalg.solve(Q[:3, :3], v[6:9]/2)
    T = np.eye(4)
    T[3, :3] = center
    Qc = T @ Q @ T.T
    eig_val, eig_vec = np.linalg.eig(Qc[:3, :3]/(-Qc[3, 3]))
    return center, np.sqrt(1.0/np.abs(eig_val)), np.linalg.inv(eig_vec)
