"""
Stripe and noise measures of sinograms: pixel noise from neighbouring
views, the stripe signal per detector column, and the stripe level
relative to noise. A detector error that does not change over the views
is a stripe in the sinogram and a ring in the reconstruction.

Variables
---------
Stems and affixes follow the package variable library (sino, na, nu).
Symbols used only here:

    width   int     running-median width along u [bins]
    noise   float   pixel noise of the sinogram [value]

Conventions
-----------
Sinograms are (na, nu) or (na, nv, nu); views are axis 0 and u the last
axis. The sample rotates, so its own mean over the views is smooth along
u; stripes are not.
"""

import numpy as np
from scipy import ndimage as ndi

from vir.core import robust_std


def noise_sigma(sino):
    """
    Return the pixel noise of a sinogram: the robust standard deviation of
    the differences between neighbouring views over sqrt(2) (the sample
    barely moves from one view to the next).

    Parameters
    ----------
    sino : (na, nu) or (na, nv, nu) array_like
        Sinogram.

    Returns
    -------
    float
        Noise [value].
    """
    return robust_std(np.diff(np.asarray(sino), axis=0))/np.sqrt(2)


def stripe_profile(sino, width=15):
    """
    Return the stripe signal per detector column: the mean over the views
    minus its running median along u.

    Parameters
    ----------
    sino : (na, nu) or (na, nv, nu) array_like
        Sinogram; NaN values are left out of the mean.
    width : int, optional
        Running-median width [bins]. Default is 15.

    Returns
    -------
    (nu,) or (nv, nu) ndarray
    """
    col = np.nanmean(np.asarray(sino), axis=0)
    size = (1,)*(col.ndim - 1) + (width,)
    return col - ndi.median_filter(col, size, mode="nearest")


def stripe_level(sino, noise=None, width=15):
    """
    Return the stripe level of a sinogram: the robust standard deviation
    of stripe_profile, over the level pure noise would give
    (noise/sqrt(na)) when noise is given.

    About 1 means no stripes above the noise; several means visible rings.

    Parameters
    ----------
    sino : (na, nu) or (na, nv, nu) array_like
        Sinogram.
    noise : float, optional
        Pixel noise (noise_sigma). Default returns the unscaled level.
    width : int, optional
        Running-median width [bins]. Default is 15.

    Returns
    -------
    float
    """
    sino = np.asarray(sino)
    sig = robust_std(stripe_profile(sino, width))
    if noise:
        return sig/(noise/np.sqrt(sino.shape[0]))
    return sig
