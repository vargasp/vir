"""
Helpers shared by the iterative reconstructions (sirt, wls). Private: the
public functions are in vir.recon.sirt and vir.recon.wls.

Variables
---------
Stems and affixes follow the package variable library (img, mask). Symbols
used only here:

    callback          callable  callback(k, img) or callback(k, img,
                                misfit) after iteration k
    prox              callable  img -> img after each step
    lo, hi            float, ndarray or None  lower and upper bounds
    m                 ndarray   mask as float32 (1 = may change)
"""

import inspect

import numpy as np


def safe_inverse(a, out=None):
    """
    Return 1/a where a > 0 and 0 elsewhere.

    Parameters
    ----------
    a : array_like
        Values to invert.
    out : ndarray, optional
        float32 array of a's shape to write into. Default is a new array.

    Returns
    -------
    inv : ndarray
        1/a where a > 0, else 0 (float32).
    """
    a = np.asarray(a, dtype=np.float32)
    if out is None:
        out = np.zeros_like(a)
    pos = a > 0
    np.divide(np.float32(1.0), a, out=out, where=pos)
    out[~pos] = 0.0
    return out


def wants_misfit(callback):
    """
    Return True if callback takes a third positional argument (misfit).

    Parameters
    ----------
    callback : callable or None
        Iteration callback.

    Returns
    -------
    wants : bool
        False for None and for callables whose signature cannot be read.
    """
    if callback is None:
        return False
    try:
        params = inspect.signature(callback).parameters.values()
    except (TypeError, ValueError):
        return False
    n = sum(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
            for p in params)
    return n >= 3 or any(p.kind == p.VAR_POSITIONAL for p in params)


def call_back(callback, want_misfit, k, img, misfit):
    """Call callback(k, img, misfit) or callback(k, img); None does
    nothing."""
    if callback is None:
        return
    if want_misfit:
        callback(k, img, misfit)
    else:
        callback(k, img)


def constrain(img, prox, lo, hi, m, img0):
    """
    Return img after the prox step, the bounds and the mask, in that order.

    Parameters
    ----------
    img : ndarray
        Image after the update step (float32).
    prox : callable or None
        img -> img, e.g. vir.recon.tv.make_prox(lam).
    lo, hi : float, ndarray or None
        Bounds; None for none.
    m : ndarray or None
        Mask as float32 (1 = may change); None for all voxels.
    img0 : ndarray
        Values kept outside the mask.

    Returns
    -------
    img : ndarray
        Constrained image (float32).
    """
    if prox is not None:
        img = np.asarray(prox(img), dtype=np.float32)
    if lo is not None or hi is not None:
        img = np.clip(img, lo, hi).astype(np.float32)
    if m is not None:
        img = np.where(m > 0, img, img0).astype(np.float32)
    return img
