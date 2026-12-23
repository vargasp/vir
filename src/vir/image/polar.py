"""
Polar coordinates of images: radius and angle maps, values on a circle,
and resampling between Cartesian and polar grids (replaces scikit-image
warp_polar).

Variables
---------
Stems and affixes follow the package variable library (img, shape,
d_pix, pt_c, r, ang). Symbols used only here:

    img_pol           (n_ang, n_r)  image on a polar grid: row i at angle
                                    2*pi*i/n_ang, column j at radius
                                    j*r_max/n_r
    n_ang, n_r        int       polar grid size
    r_max             float     radius of the last polar column + 1 step
                                [pixels]
    coverage, ang0    float     angular range and start [rad]

Conventions
-----------
Images are img[ix, iy]; centres pt_c are in index units and default to
the image centre ((nx - 1)/2, (ny - 1)/2). Angles run from +x (axis 0)
towards +y (axis 1).
"""

import numpy as np
from scipy.ndimage import map_coordinates


def _center(shape, pt_c):
    """Return pt_c, defaulting to the image centre [index]."""
    if pt_c is None:
        return ((shape[0] - 1)/2.0, (shape[1] - 1)/2.0)
    return pt_c


def polar_coords(shape, d_pix=1.0, pt_c=None):
    """
    Return the radius and angle of every pixel centre.

    Parameters
    ----------
    shape : (2,) tuple of int
        (nx, ny).
    d_pix : float or (2,) array_like, optional
        Pixel size [length]. Default is 1.
    pt_c : (2,) array_like, optional
        Origin [index]. Default is the image centre.

    Returns
    -------
    r : (nx, ny) ndarray
        Radius [length].
    ang : (nx, ny) ndarray
        Angle from +x towards +y, in (-pi, pi] [rad].
    """
    d_pix = np.broadcast_to(np.asarray(d_pix, dtype=float), (2,))
    c0, c1 = _center(shape, pt_c)
    x = (np.arange(shape[0]) - c0)[:, None]*d_pix[0]
    y = (np.arange(shape[1]) - c1)[None, :]*d_pix[1]
    return np.hypot(x, y), np.arctan2(y, x)


def values_on_circle(img, r, pt_c=None, n=100, coverage=2*np.pi, ang0=0.0):
    """
    Return image values interpolated at n points on a circle.

    Parameters
    ----------
    img : (nx, ny) array_like
        Image.
    r : float
        Radius [pixels].
    pt_c : (2,) array_like, optional
        Centre [index]. Default is the image centre.
    n : int, optional
        Number of points. Default is 100.
    coverage : float, optional
        Arc covered [rad]; the points are coverage/n apart. Default 2*pi.
    ang0 : float, optional
        Angle of the first point [rad]. Default is 0.

    Returns
    -------
    (n,) ndarray
        Linearly interpolated values; NaN outside the image.
    """
    img = np.asarray(img, dtype=float)
    c0, c1 = _center(img.shape, pt_c)
    ang = np.linspace(0, coverage, n, endpoint=False) + ang0
    coords = np.array([r*np.cos(ang) + c0, r*np.sin(ang) + c1])
    return map_coordinates(img, coords, order=1, mode='constant',
                           cval=np.nan)


def _default_r_max(shape):
    """Return the half diagonal of an image [pixels]."""
    return float(np.hypot(shape[0]/2.0, shape[1]/2.0))


def cart_to_polar(img, n_ang=360, n_r=None, r_max=None, pt_c=None, order=1):
    """
    Return an image resampled on a polar grid.

    Parameters
    ----------
    img : (nx, ny) array_like
        Image.
    n_ang : int, optional
        Angles (rows). Default is 360.
    n_r : int, optional
        Radii (columns). Default is ceil(r_max).
    r_max : float, optional
        Outer radius [pixels]. Default is the half diagonal.
    pt_c : (2,) array_like, optional
        Centre [index]. Default is the image centre.
    order : int, optional
        Spline order. Default is 1.

    Returns
    -------
    img_pol : (n_ang, n_r) ndarray
        0 outside the image, fading linearly to 0 over the half pixel
        beyond its edge.
    """
    img = np.asarray(img, dtype=float)
    if r_max is None:
        r_max = _default_r_max(img.shape)
    if n_r is None:
        n_r = int(np.ceil(r_max))
    c0, c1 = _center(img.shape, pt_c)
    ang = 2*np.pi*np.arange(n_ang)/n_ang
    r = np.arange(n_r)*r_max/n_r
    coords = np.array([c0 + np.outer(np.cos(ang), r),
                       c1 + np.outer(np.sin(ang), r)])
    # grid-constant fades to 0 over the half pixel beyond the edge, as
    # scikit-image's warp_polar did
    return map_coordinates(img, coords, order=order, mode='grid-constant',
                           cval=0.0)


def polar_to_cart(img_pol, shape, r_max=None, pt_c=None, order=3):
    """
    Return a polar image (as from cart_to_polar) resampled on a pixel
    grid.

    Parameters
    ----------
    img_pol : (n_ang, n_r) array_like
        Polar image.
    shape : (2,) tuple of int
        (nx, ny) of the result.
    r_max : float, optional
        Outer radius of img_pol [pixels]. Default is the half diagonal of
        shape.
    pt_c : (2,) array_like, optional
        Centre [index]. Default is the image centre.
    order : int, optional
        Spline order. Default is 3.

    Returns
    -------
    img : (nx, ny) ndarray
        0 beyond r_max.
    """
    img_pol = np.asarray(img_pol, dtype=float)
    n_ang, n_r = img_pol.shape
    if r_max is None:
        r_max = _default_r_max(shape)
    r, ang = polar_coords(shape, 1.0, pt_c)
    # Row n_ang repeats row 0, so angles just below 2*pi interpolate
    # towards 0 instead of falling off the grid
    img_pol = np.vstack((img_pol, img_pol[:1]))
    coords = np.array([(ang % (2*np.pi))*n_ang/(2*np.pi), r*n_r/r_max])
    return map_coordinates(img_pol, coords, order=order, mode='constant',
                           cval=0.0)
