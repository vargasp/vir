"""
Circular masks for 2-D images and spherical masks for volumes.

Variables
---------
Stems and affixes follow the package variable library (img, r). Symbols
used only here:

    shape   (nx, ny) or (nx, ny, nz)   image or volume shape
    c       (2,) or (3,)   circle or sphere centre [index units]
    fill    scalar     value given to pixels outside the circle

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
