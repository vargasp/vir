"""
Weighted least squares for any forward and back projector pair, with
bounds, a support mask and an optional proximal step (e.g. TV), and the
Poisson linearisation that turns counts into weighted data.

Variables
---------
Stems and affixes follow the package variable library (img, sino, n_iter,
lam, mask). Symbols used only here:

    fp, bp            callable  forward projection img -> sino and its
                                adjoint sino -> img
    sino_w            ndarray   weight per sinogram bin, the inverse
                                variance (0 = unused bin)
    D                 ndarray   bp(sino_w*fp(mask)), the separable
                                majoriser of the normal matrix
    prox              callable  img -> img after each step, e.g. a TV
                                proximal step
    n, n0, dn0        ndarray   measured counts, expected counts and their
                                derivative with respect to the sinogram
                                value

    sw                ndarray   sqrt(sino_w), kept instead of sino_w

Conventions
-----------
wls minimises 1/2 sum sino_w*(sino - fp(img))^2 over img with

    img += lam*mask*bp(sino_w*(sino - fp(img)))/D,   D = bp(sino_w*fp(mask)).

For non-negative fp and sino_w, diag(D) majorises the normal matrix
A^T W A, so the step decreases the objective for 0 < lam < 2 and converges
to a weighted least-squares solution (the separable-paraboloidal-surrogate
step of transmission tomography). vir.recon.sirt.sirt is the related
row-normalised update; with sino_w = sqrt(w) it converges to weights
sqrt(w)/fp(1) rather than w.

A prox step after each update gives proximal gradient descent (ISTA). The
prox uses the plain Euclidean metric while the step uses 1/D, so at the
fixed point the penalty acts with a weight proportional to D: stronger
where the data are rich.
"""

import numpy as np


from vir.recon.sirt import _safe_inverse


def poisson_linearize(n, n0, dn0):
    """
    Return Poisson counts as a linearised residual and its weight.

    Parameters
    ----------
    n : array_like
        Measured counts.
    n0 : array_like
        Expected counts at the reference sinogram value.
    dn0 : array_like
        Derivative of the expected counts with respect to the sinogram
        value (e.g. counts per unit length).

    Returns
    -------
    resid : ndarray
        (n - n0)/dn0, the change of the sinogram value that one Fisher-
        scoring step of the Poisson likelihood gives.
    weight : ndarray
        dn0^2/n0, the Fisher information: the inverse variance of resid.
        Both are 0 where n0 <= 0 or dn0 == 0 (no information).

    Notes
    -----
    Near the reference the negative log-likelihood is
    1/2 sum weight*(resid - delta)^2 + const, so wls with sino = resid and
    sino_w = weight reconstructs the change delta. Zero counts need no
    special care: they give resid = -n0/dn0 with a small weight.
    """
    n, n0, dn0 = np.broadcast_arrays(np.asarray(n, dtype=float),
                                     np.asarray(n0, dtype=float),
                                     np.asarray(dn0, dtype=float))
    ok = (n0 > 0) & (dn0 != 0)
    resid = np.zeros(n.shape)
    weight = np.zeros(n.shape)
    resid[ok] = (n[ok] - n0[ok])/dn0[ok]
    weight[ok] = dn0[ok]**2/n0[ok]
    return resid, weight


def wls(sino, fp, bp, img_shape, sino_w=None, n_iter=50, lam=1.0, img0=None,
        mask=None, bounds=(None, None), prox=None, callback=None,
        sino_sw=None):
    """
    Return a weighted least-squares reconstruction.

    Parameters
    ----------
    sino : array_like
        Data, in the layout fp returns. NaN marks bins that were not
        measured.
    fp : callable
        Forward projector, img (img_shape) -> sinogram, non-negative.
    bp : callable
        Back projector, the adjoint of fp (any constant scale).
    img_shape : tuple of int
        Image shape.
    sino_w : array_like
        Weight per bin (inverse variance), >= 0. Give this or sino_sw.
    n_iter : int, optional
        Number of iterations. Default is 50.
    lam : float, optional
        Relaxation factor, 0 < lam < 2. Default is 1.
    img0 : array_like, optional
        Starting image; also the value kept outside the mask. Default is
        zeros.
    mask : array_like of bool, optional
        Voxels that may change. Default is all.
    bounds : (lo, hi), optional
        Lower and upper bounds (scalars or arrays, None for none) applied
        after each step. Default is no bounds.
    prox : callable, optional
        Called as prox(img) after each step, before the bounds; returns the
        new image (e.g. a TV proximal step).
    callback : callable, optional
        Called as callback(k, img, misfit) after iteration k (from 1), with
        misfit = sum sino_w*(sino - fp(img))^2 of the image before that
        iteration's step (twice the objective).
    sino_sw : array_like, optional
        sqrt(sino_w) in place of sino_w: used as given, which saves one
        sinogram-sized array.

    Returns
    -------
    img : ndarray
        Reconstruction (float32), shape img_shape.

    Raises
    ------
    ValueError
        If lam is not in (0, 2), n_iter is negative, the weights are
        negative, or neither or both of sino_w and sino_sw are given.

    Notes
    -----
    Sinogram-sized memory: the data, sqrt of the weights and one residual
    (all float32), plus whatever fp and bp need.
    """
    if not 0 < lam < 2:
        raise ValueError(f"lam = {lam}: must be in (0, 2)")
    if n_iter < 0:
        raise ValueError(f"n_iter = {n_iter}: must be >= 0")
    if (sino_w is None) == (sino_sw is None):
        raise ValueError("give one of sino_w and sino_sw")
    if sino_sw is None:
        sino_w = np.asarray(sino_w, dtype=np.float32)
        if (sino_w < 0).any():
            raise ValueError("sino_w must be >= 0")
        sw = np.sqrt(sino_w, dtype=np.float32)
    else:
        sw = np.asarray(sino_sw, dtype=np.float32)
        if (sw < 0).any():
            raise ValueError("sino_sw must be >= 0")
    sino = np.asarray(sino, dtype=np.float32)
    finite = np.isfinite(sino)
    if not finite.all():
        sw = np.where(finite, sw, np.float32(0.0))
        sino = np.where(finite, sino, np.float32(0.0))
    del finite

    m = (np.ones(img_shape, dtype=np.float32) if mask is None
         else np.asarray(mask, dtype=np.float32))
    a1 = np.asarray(fp(m), dtype=np.float32)
    a1 *= sw
    a1 *= sw
    C = _safe_inverse(bp(a1))                     # 1/D, D = bp(w*fp(mask))
    del a1
    C *= m
    C *= np.float32(lam)
    img0 = (np.zeros(img_shape, dtype=np.float32) if img0 is None
            else np.asarray(img0, dtype=np.float32))
    img = img0.copy()
    lo, hi = bounds
    for k in range(1, n_iter + 1):
        resid = np.asarray(fp(img), dtype=np.float32)
        np.subtract(sino, resid, out=resid)
        resid *= sw
        misfit = float(np.vdot(resid, resid))
        resid *= sw                               # w*(sino - fp(img))
        img += C*bp(resid)
        del resid
        if prox is not None:
            img = np.asarray(prox(img), dtype=np.float32)
        if lo is not None or hi is not None:
            img = np.clip(img, lo, hi).astype(np.float32)
        if mask is not None:
            img = np.where(m > 0, img, img0).astype(np.float32)
        if callback is not None:
            callback(k, img, misfit)
    return img
