"""
Total variation of an image, and its proximal operator (TV denoising).

Variables
---------
Stems and affixes follow the package variable library (img, mask, n_iter,
lam). Symbols used only here:

    p                 list of ndarray   dual variable of the TV prox, one
                                        array per axis (warm start)
    edges             list of ndarray   per axis, True where the forward
                                        difference stays inside the mask
    tau               float             dual step, 1/(4*ndim)

Conventions
-----------
TV is isotropic: the sum over voxels of the length of the forward-
difference gradient. With a mask, differences that leave the mask are
dropped, so the mask's boundary is not penalised (e.g. an object's
surface when only its interior is reconstructed). Works in 2-D and 3-D.
make_prox wraps tv_prox for the prox argument of vir.recon.sirt.sirt and
vir.recon.wls.wls, carrying p from one call to the next.
"""

import numpy as np


def _edges(shape, mask):
    """Return per axis the mask of forward differences inside the mask."""
    m = np.ones(shape, dtype=bool) if mask is None else np.asarray(mask, bool)
    if m.shape != tuple(shape):
        raise ValueError(f"mask shape {m.shape}: expected {tuple(shape)}")
    edges = []
    for ax in range(m.ndim):
        e = np.zeros(m.shape, dtype=bool)
        lo = [slice(None)]*m.ndim
        hi = [slice(None)]*m.ndim
        lo[ax] = slice(0, -1)
        hi[ax] = slice(1, None)
        e[tuple(lo)] = m[tuple(lo)] & m[tuple(hi)]
        edges.append(e)
    return edges


def _grad(u, edges, out):
    """Forward differences, zero where an edge leaves the mask."""
    for ax, (e, g) in enumerate(zip(edges, out)):
        g.fill(0.0)
        lo = [slice(None)]*u.ndim
        hi = [slice(None)]*u.ndim
        lo[ax] = slice(0, -1)
        hi[ax] = slice(1, None)
        np.subtract(u[tuple(hi)], u[tuple(lo)], out=g[tuple(lo)])
        g *= e
    return out


def _div(p, out):
    """Negative adjoint of _grad (p is zero wherever _grad is)."""
    out.fill(0.0)
    for ax, q in enumerate(p):
        lo = [slice(None)]*q.ndim
        hi = [slice(None)]*q.ndim
        lo[ax] = slice(0, -1)
        hi[ax] = slice(1, None)
        out += q
        out[tuple(hi)] -= q[tuple(lo)]
    return out


def tv_norm(img, mask=None):
    """
    Return the isotropic total variation of an image.

    Parameters
    ----------
    img : (nx, ny) or (nx, ny, nz) array_like
        Image.
    mask : array_like of bool, optional
        Only differences between voxels inside the mask count. Default is
        all voxels.

    Returns
    -------
    tv : float
        Sum over voxels of the gradient length.
    """
    img = np.asarray(img, dtype=np.float32)
    edges = _edges(img.shape, mask)
    g = _grad(img, edges, [np.empty_like(img) for _ in edges])
    return float(np.sqrt(sum(gi*gi for gi in g)).sum())


def tv_prox(img, lam, mask=None, n_iter=10, p=None):
    """
    Return argmin_u 1/2 ||u - img||^2 + lam*TV(u) (Chambolle 2004).

    Parameters
    ----------
    img : (nx, ny) or (nx, ny, nz) array_like
        Image to denoise.
    lam : float
        TV weight [image units x voxels]; 0 returns a copy of img.
    mask : array_like of bool, optional
        TV counts only differences inside the mask. Default is all.
    n_iter : int, optional
        Dual iterations. Default is 10, enough when p is warm-started
        from the previous call of an iterative reconstruction.
    p : list of ndarray, optional
        Dual variable from a previous call (warm start). Default is zeros.

    Returns
    -------
    u : ndarray
        Denoised image (float32).
    p : list of ndarray
        Dual variable, to pass to the next call.

    Notes
    -----
    A uniform blob B of contrast c in a flat background loses about
    lam*area(B)/volume(B) of contrast per call (voxel units): small and
    thin features go first.
    """
    img = np.asarray(img, dtype=np.float32)
    edges = _edges(img.shape, mask)
    if p is None:
        p = [np.zeros_like(img) for _ in edges]
    if lam <= 0:
        return img.copy(), p
    tau = np.float32(1.0/(4.0*img.ndim))          # ||div||^2 <= 4*ndim
    dv = np.empty_like(img)
    g = [np.empty_like(img) for _ in edges]
    nrm = np.empty_like(img)
    inv_lam = np.float32(1.0/lam)
    for _ in range(n_iter):
        _div(p, dv)
        dv -= img*inv_lam
        _grad(dv, edges, g)
        np.multiply(g[0], g[0], out=nrm)
        for gi in g[1:]:
            nrm += gi*gi
        np.sqrt(nrm, out=nrm)
        nrm *= tau
        nrm += 1.0
        for pi, gi in zip(p, g):
            gi *= tau
            pi += gi
            pi /= nrm
    _div(p, dv)
    return img - np.float32(lam)*dv, p


def make_prox(lam, mask=None, n_iter=10):
    """
    Return a TV proximal step that warm-starts from its previous call.

    Parameters
    ----------
    lam : float
        TV weight [image units x voxels], as in tv_prox.
    mask : array_like of bool, optional
        TV counts only differences inside the mask. Default is all.
    n_iter : int, optional
        Dual iterations per call. Default is 10.

    Returns
    -------
    prox : callable
        prox(img) -> u (float32), for the prox argument of sirt and wls.
        The dual variable is kept between calls and reset when the image
        shape changes; prox.reset() clears it.

    Examples
    --------
    >>> img = wls(sino, fp, bp, shape, sino_w=w, prox=make_prox(0.01))
    """
    state = {"p": None}

    def prox(img):
        p = state["p"]
        if p is not None and p[0].shape != np.shape(img):
            p = None
        u, state["p"] = tv_prox(img, lam, mask=mask, n_iter=n_iter, p=p)
        return u

    def reset():
        state["p"] = None

    prox.reset = reset
    return prox
