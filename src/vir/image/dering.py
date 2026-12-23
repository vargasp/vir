"""
Ring-artefact removal in reconstructed slices by median filtering in
polar coordinates. Reference: "Comparison of ring artifact correction
methods for flat-detector CT", Phys. Med. Biol. 54 (2009) 3881 (the
paper kept with the old dering module).

The slice is moved to a polar grid, where rings become straight lines
along the angle axis. A radial median filter removes them from a copy;
the difference (image minus filtered) holds the rings plus noise, and an
azimuthal median filter keeps only the rings. That ring image, moved
back to the pixel grid, is subtracted from the slice.

Variables
---------
Stems and affixes follow the package variable library (img). Symbols used
only here:

    img_pol           (n_ang, n_r)  slice on a polar grid
    kernel_r          int       radial median length [polar samples]
    kernel_az         int       azimuthal median length [polar samples]
    n_ring            int       annuli; the kernels grow from the centre
                                outwards in n_ring steps
    thresh_min, thresh_max      clip the slice before filtering
    art_min, art_max            clip the ring image

Conventions
-----------
Images are img[ix, iy]; the rotation centre is the image centre.
"""

import numpy as np
from scipy.ndimage import median_filter

from vir.image.polar import cart_to_polar, polar_to_cart


def polar_median_filter(img_pol, kernel_max, axis, n_ring=3):
    """
    Return a polar image median-filtered along one axis, with a kernel
    that grows with radius.

    Parameters
    ----------
    img_pol : (n_ang, n_r) array_like
        Polar image.
    kernel_max : int
        Kernel length in the outermost annulus; annulus k of n_ring uses
        round(kernel_max*k/n_ring).
    axis : {0, 1}
        0 filters along the angle (wrapping), 1 along the radius
        (reflecting).
    n_ring : int, optional
        Number of annuli. Default is 3.

    Returns
    -------
    (n_ang, n_r) ndarray

    Raises
    ------
    ValueError
        If axis is not 0 or 1.
    """
    img_pol = np.asarray(img_pol, dtype=float)
    kernels = np.rint(kernel_max*np.arange(1, n_ring + 1)/n_ring).astype(int)
    edges = np.rint(img_pol.shape[1]*np.arange(n_ring + 1)/n_ring)
    edges = edges.astype(int)
    if axis == 0:
        sizes = [(k, 1) for k in kernels]
        mode = 'wrap'
    elif axis == 1:
        sizes = [(1, k) for k in kernels]
        mode = 'reflect'
    else:
        raise ValueError(f"axis = {axis}: must be 0 or 1")

    out = np.zeros(img_pol.shape)
    for k, size in enumerate(sizes):
        ring = slice(edges[k], edges[k + 1])
        out[:, ring] = median_filter(img_pol, size, mode=mode)[:, ring]
    return out


def dering(img, thresh_min=None, thresh_max=None, art_min=-30.0,
           art_max=30.0, kernel_az=11, kernel_r=21, n_ring=3, n_ang=1440,
           return_art=False):
    """
    Return a slice with ring artefacts removed.

    Parameters
    ----------
    img : (nx, ny) array_like
        Reconstructed slice.
    thresh_min, thresh_max : float, optional
        Clip the slice to this range before filtering, so edges of strong
        objects do not leak into the ring image. Default is the slice's
        own range.
    art_min, art_max : float, optional
        Clip the ring image to this range. Default is -30 and 30.
    kernel_az, kernel_r : int, optional
        Azimuthal and radial median lengths in the outermost annulus.
        Default is 11 and 21.
    n_ring : int, optional
        Annuli with growing kernels. Default is 3.
    n_ang : int, optional
        Angles of the polar grid. Default is 1440.
    return_art : bool, optional
        Also return the ring image. Default is False.

    Returns
    -------
    img_c : (nx, ny) ndarray
        Corrected slice.
    art : (nx, ny) ndarray
        Ring image, only if return_art.
    """
    img = np.asarray(img, dtype=float)
    lo = img.min() if thresh_min is None else thresh_min
    hi = img.max() if thresh_max is None else thresh_max

    r_max = float(np.hypot(img.shape[0]/2.0, img.shape[1]/2.0))
    n_r = int(np.ceil(r_max))
    img_pol = cart_to_polar(img.clip(lo, hi), n_ang, n_r, r_max)

    # Rings: what the radial median removes, cleaned by an azimuthal median
    art_pol = (img_pol - polar_median_filter(img_pol, kernel_r, 1, n_ring))
    art_pol = polar_median_filter(art_pol.clip(art_min, art_max), kernel_az,
                                  0, n_ring)
    art = polar_to_cart(art_pol, img.shape, r_max)
    if return_art:
        return img - art, art
    return img - art
