"""
SIRT (simultaneous iterative reconstruction technique) for any forward and
back projector pair, e.g. dd_fp_square with dd_bp_square(norm=False).

Variables
---------
Stems and affixes follow the package variable library (img, sino,
n_iter). Symbols used only here:

    fp, bp            callable  forward projection img -> sino and its
                                adjoint sino -> img
    lam               float     relaxation factor
    sino_w            ndarray   per-bin weight or mask (0 = unused bin)
    R, C              ndarray   inverse row sums (sinogram) and inverse
                                column sums (image), 0 where the sum is 0

Conventions
-----------
img_{k+1} = img_k + lam*C*bp(R*(sino - fp(img_k))), with R = sino_w/fp(1)
and C = 1/bp(sino_w). Any constant scale of fp or bp cancels, so the
projectors' default normalisation (norm=True) gives the same iterates as
the bare adjoint. Bins with sino_w = 0, or with NaN in sino, take no part.
"""

import numpy as np


def _safe_inverse(a):
    """Return 1/a where a > 0 and 0 elsewhere."""
    a = np.asarray(a, dtype=float)
    out = np.zeros_like(a)
    np.divide(1.0, a, out=out, where=a > 0)
    return out


def sirt(sino, fp, bp, img_shape, n_iter=50, lam=1.0, img0=None,
         sino_w=None, nonneg=False, callback=None):
    """
    Return a SIRT reconstruction.

    Parameters
    ----------
    sino : array_like
        Measured sinogram, in the layout fp returns. NaN marks bins that
        were not measured.
    fp : callable
        Forward projector, img (img_shape) -> sinogram.
    bp : callable
        Back projector, the adjoint of fp (any constant scale).
    img_shape : tuple of int
        Image shape.
    n_iter : int, optional
        Number of iterations. Default is 50.
    lam : float, optional
        Relaxation factor, 0 < lam < 2. Default is 1.
    img0 : array_like, optional
        Starting image. Default is zeros.
    sino_w : array_like, optional
        Weight or mask per sinogram bin. Default is 1 for every finite bin.
    nonneg : bool, optional
        Clip negative values after each iteration. Default is False.
    callback : callable, optional
        Called as callback(k, img) after iteration k (from 1).

    Returns
    -------
    img : ndarray
        Reconstruction (float32), shape img_shape.

    Raises
    ------
    ValueError
        If lam is not in (0, 2) or n_iter is negative.
    """
    if not 0 < lam < 2:
        raise ValueError(f"lam = {lam}: must be in (0, 2)")
    if n_iter < 0:
        raise ValueError(f"n_iter = {n_iter}: must be >= 0")

    sino = np.asarray(sino, dtype=np.float32)
    finite = np.isfinite(sino)
    if sino_w is None:
        sino_w = finite.astype(np.float32)
    else:
        sino_w = np.where(finite, np.asarray(sino_w, dtype=np.float32), 0.0)
    sino = np.where(finite, sino, 0.0).astype(np.float32)

    R = sino_w*_safe_inverse(fp(np.ones(img_shape, dtype=np.float32)))
    C = _safe_inverse(bp(sino_w.astype(np.float32)))

    if img0 is None:
        img = np.zeros(img_shape, dtype=np.float32)
    else:
        img = np.array(img0, dtype=np.float32)
    for k in range(1, n_iter + 1):
        resid = (R*(sino - fp(img))).astype(np.float32)
        img += (lam*C*bp(resid)).astype(np.float32)
        if nonneg:
            np.clip(img, 0.0, None, out=img)
        if callback is not None:
            callback(k, img)
    return img
