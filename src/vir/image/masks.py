"""
Circular masks for 2-D images, spherical masks for volumes, box masks
for either, and masks of outlier pixels with a median fill.

Variables
---------
Stems and affixes follow the package variable library (img, r). Symbols
used only here:

    shape   (nx, ny) or (nx, ny, nz)   image or volume shape
    c       (2,) or (3,)   circle, sphere or box centre [index units]
    half    int or tuple   box half-width per axis [index units]
    fill    scalar     value given to pixels outside the circle
    rel     float      allowed deviation from the local median (fraction)
    size    int        median window [pixels]

Conventions
-----------
Positions are in index units: pixel (ix, iy) sits at (ix, iy), so the
centre of an n-pixel axis is (n - 1)/2 and a centred mask is symmetric.
"""

import numpy as np


def circle_mask(shape, r=None, c=None):
    """
    Return a boolean mask that is True inside a circle.

    Parameters
    ----------
    shape : (2,) tuple of int
        Image shape (nx, ny).
    r : float, optional
        Radius [pixels]. Default is min(nx, ny)/2.
    c : (2,) array_like, optional
        Centre [index units]. Default is the image centre,
        ((nx - 1)/2, (ny - 1)/2).

    Returns
    -------
    mask : (nx, ny) bool ndarray
        True where (ix - cx)^2 + (iy - cy)^2 <= r^2.
    """
    nx, ny = shape
    if r is None:
        r = min(nx, ny)/2.0
    if c is None:
        c = ((nx - 1)/2.0, (ny - 1)/2.0)

    x = np.arange(nx)[:, np.newaxis] - c[0]
    y = np.arange(ny)[np.newaxis, :] - c[1]
    return x**2 + y**2 <= r**2


def sphere_mask(shape, r=None, c=None):
    """
    Return a boolean mask that is True inside a sphere.

    Parameters
    ----------
    shape : (3,) tuple of int
        Volume shape (nx, ny, nz).
    r : float, optional
        Radius [voxels]. Default is min(shape)/2.
    c : (3,) array_like, optional
        Centre [index units]. Default is the volume centre,
        ((nx - 1)/2, (ny - 1)/2, (nz - 1)/2).

    Returns
    -------
    mask : (nx, ny, nz) bool ndarray
        True where the voxel centre is within r of c.
    """
    if r is None:
        r = min(shape)/2.0
    if c is None:
        c = [(n - 1)/2.0 for n in shape]
    x = np.arange(shape[0])[:, None, None] - c[0]
    y = np.arange(shape[1])[None, :, None] - c[1]
    z = np.arange(shape[2])[None, None, :] - c[2]
    return x**2 + y**2 + z**2 <= r**2


def box_mask(shape, c, half):
    """
    Return a boolean mask that is True inside a box around a point.

    Parameters
    ----------
    shape : tuple of int
        Image or volume shape, e.g. (nx, ny) or (nx, ny, nz).
    c : array_like
        Box centre [index units], one value per axis of shape.
    half : int or array_like
        Half-width [index units], shared or one per axis: the box holds
        the elements within half of c on every axis (2*half + 1 wide for an
        integer centre).

    Returns
    -------
    mask : bool ndarray of the given shape
        True where |i_k - c_k| <= half_k on every axis k.

    Raises
    ------
    ValueError
        If c does not have one value per axis.

    Notes
    -----
    To leave a feature out of every z slice of a volume, make the mask for
    the (nx, ny) plane; noise_std in vir.image.resolution broadcasts it
    over z.
    """
    c = np.atleast_1d(np.asarray(c, dtype=float))
    if c.size != len(shape):
        raise ValueError(f"c: expected {len(shape)} values, got {c.size}")
    half = np.broadcast_to(np.asarray(half, dtype=float), c.shape)
    mask = np.ones(shape, dtype=bool)
    for k, (n, ck, hk) in enumerate(zip(shape, c, half)):
        inside = np.abs(np.arange(n) - ck) <= hk
        mask &= inside.reshape([-1 if j == k else 1
                                for j in range(len(shape))])
    return mask


def mask_outside_circle(img, r=None, c=None, fill=0.0):
    """
    Return a copy of an image with the pixels outside a circle set to fill.

    Parameters
    ----------
    img : (nx, ny) array_like
        Image.
    r : float, optional
        Radius [pixels]. Default is min(nx, ny)/2.
    c : (2,) array_like, optional
        Centre [index units]. Default is the image centre.
    fill : scalar, optional
        Value outside the circle. Default is 0.0.

    Returns
    -------
    img_m : (nx, ny) ndarray
        The masked copy.
    """
    img = np.asarray(img)
    return np.where(circle_mask(img.shape, r, c), img, fill)


def outlier_mask(img, rel=0.06, size=3):
    """
    Return a mask of pixels that deviate from their local median by more
    than a fraction of it (hot or dead pixels, dust).

    Parameters
    ----------
    img : array_like
        Image or volume, positive (e.g. an averaged white field).
    rel : float, optional
        Allowed relative deviation. Default is 0.06.
    size : int, optional
        Median window [pixels]. Default is 3.

    Returns
    -------
    mask : bool ndarray
        True for outliers.
    """
    from scipy.ndimage import median_filter
    img = np.asarray(img)
    m = median_filter(img, size)
    return np.abs(img - m) > rel*m


def fill_masked(img, mask, size=3):
    """
    Return an image with masked pixels replaced by the local median.

    Parameters
    ----------
    img : array_like
        Image or volume.
    mask : bool array_like
        True for pixels to replace.
    size : int, optional
        Median window [pixels]. Default is 3.

    Returns
    -------
    ndarray
        Copy of img with the masked pixels filled.
    """
    from scipy.ndimage import median_filter
    img = np.asarray(img)
    return np.where(mask, median_filter(img, size), img)
