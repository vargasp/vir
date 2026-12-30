"""
SIRT (simultaneous iterative reconstruction technique) for any forward and
back projector pair, e.g. dd_fp_cone_3d with dd_bp_cone_3d(norm=False).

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
    mask              ndarray   voxels that may change (the support)
    prox              callable  img -> img after each step, e.g. a TV
                                proximal step (vir.recon.tv.make_prox)
    misfit            float     sum (sino_w*(sino - fp(img)))^2 before a
                                step

Conventions
-----------
img_{k+1} = img_k + lam*C*bp(R*(sino - fp(img_k))), with R = sino_w/fp(mask)
and C = mask/bp(sino_w). Any constant scale of fp or bp cancels, so the
projectors' default normalisation (norm=True) gives the same iterates as
the bare adjoint. Bins with sino_w = 0, or with NaN in sino, take no part.
With a mask the system is restricted to the masked voxels (row sums over
the mask only) and the others keep their img0 value.

Arrays the size of the sinogram are float32 and, apart from the sinogram,
the weights, 1/fp(mask) and one residual, none are made, so very large
sinograms fit.
"""

import numpy as np

from vir.recon._shared import (call_back, constrain, safe_inverse,
                               wants_misfit)


def _clean(sino, sino_w):
    """Return float32 sino and weights with NaN bins zeroed (copies only if
    needed)."""
    sino = np.asarray(sino, dtype=np.float32)
    finite = np.isfinite(sino)
    all_finite = bool(finite.all())
    if sino_w is None:
        sino_w = finite.astype(np.float32)
    else:
        sino_w = np.asarray(sino_w, dtype=np.float32)
        if (sino_w < 0).any():
            raise ValueError("sino_w must be >= 0")
        if not all_finite:
            sino_w = np.where(finite, sino_w, np.float32(0.0))
    if not all_finite:
        sino = np.where(finite, sino, np.float32(0.0))
    return sino, sino_w


def sirt(sino, fp, bp, img_shape, n_iter=50, lam=1.0, img0=None,
         sino_w=None, nonneg=False, callback=None, mask=None,
         bounds=(None, None), prox=None):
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
        Starting image; also the value kept outside the mask. Default is
        zeros.
    sino_w : array_like, optional
        Weight or mask per sinogram bin, >= 0. Default is 1 for every
        finite bin.
    nonneg : bool, optional
        Clip negative values after each iteration (same as bounds=(0,
        None)). Default is False.
    callback : callable, optional
        Called as callback(k, img) after iteration k (from 1), or as
        callback(k, img, misfit) if it takes three arguments, with misfit
        the sum of (sino_w*(sino - fp(img)))^2 of the image before that
        iteration's step.
    mask : array_like of bool, optional
        Voxels that may change. Default is all.
    bounds : (lo, hi), optional
        Lower and upper bounds (scalars or arrays, None for none) applied
        after each step. Default is no bounds.
    prox : callable, optional
        Called as prox(img) after each step, before the bounds; returns the
        new image (e.g. vir.recon.tv.make_prox(lam)).

    Returns
    -------
    img : ndarray
        Reconstruction (float32), shape img_shape.

    Raises
    ------
    ValueError
        If lam is not in (0, 2), n_iter is negative or sino_w has negative
        values.
    """
    if not 0 < lam < 2:
        raise ValueError(f"lam = {lam}: must be in (0, 2)")
    if n_iter < 0:
        raise ValueError(f"n_iter = {n_iter}: must be >= 0")
    sino, sino_w = _clean(sino, sino_w)
    m = (np.ones(img_shape, dtype=np.float32) if mask is None
         else np.asarray(mask, dtype=np.float32))

    inv_row = safe_inverse(fp(m))                     # 1/fp(mask)
    C = safe_inverse(bp(sino_w))
    C *= m
    C *= np.float32(lam)
    img0 = (np.zeros(img_shape, dtype=np.float32) if img0 is None
            else np.asarray(img0, dtype=np.float32))
    img = img0.copy()
    lo, hi = bounds
    if nonneg:
        lo = 0.0 if lo is None else np.maximum(lo, 0.0)
    want_misfit = wants_misfit(callback)
    for k in range(1, n_iter + 1):
        resid = np.asarray(fp(img), dtype=np.float32)
        np.subtract(sino, resid, out=resid)
        resid *= sino_w
        misfit = float(np.vdot(resid, resid)) if want_misfit else None
        resid *= inv_row
        img += C*bp(resid)
        del resid
        img = constrain(img, prox, lo, hi, None if mask is None else m, img0)
        call_back(callback, want_misfit, k, img, misfit)
    return img
