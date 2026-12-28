"""
Image registration: band-pass filtering, whole-image and patch shifts by
phase or cross correlation (sub-pixel), iterated patch shifts, masked
normalised cross correlation over all shifts, and 1-D profile shifts.

Variables
---------
Stems and affixes follow the package variable library (img). Symbols used
only here:

    a, b        (n0, n1) ndarray   reference and moved image (or patch)
    mask_a, mask_b  (n0, n1) bool  valid pixels of a and b
    s           (2,) ndarray   shift per axis [pixels]
    max_shift   float          largest accepted shift per axis [pixels]
    up          int            up-sampling factor of the sub-pixel search
    i0, j0      int            corner of a patch (axis 0, axis 1) [index]
    size        int or (2,)    patch size per axis [pixels]
    pa, pb      (n,) ndarray   reference and moved profile

Conventions
-----------
Every shift s says that b is a moved by s: b(x) ~ a(x - s), the same as
scipy.ndimage.shift(a, s) ~ b. Shifts are per array axis, (axis 0,
axis 1), so for an image img[ix, iy] they are (dx, dy) and for a detector
frame (nv, nu) they are (dv, du).

References
----------
.. [1] M. Guizar-Sicairos, S. T. Thurman and J. R. Fienup, "Efficient
   subpixel image registration algorithms", Opt. Lett. 33, 156-158
   (2008).
"""

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize_scalar


# ----------------------------------------------------------------------------
# Filtering
# ----------------------------------------------------------------------------
def bandpass(img, sig_lo=1.5, sig_hi=25.0):
    """
    Return a difference-of-Gaussians band-pass of an image.

    Parameters
    ----------
    img : array_like
        Image (any number of dimensions).
    sig_lo, sig_hi : float, optional
        Gaussian sigmas [pixels], sig_lo < sig_hi. Structure between about
        sig_lo and sig_hi pixels is kept; noise and slow gradients are
        removed. Defaults are 1.5 and 25.

    Returns
    -------
    ndarray
        Filtered image (edges replicated).
    """
    img = np.asarray(img)
    return (ndi.gaussian_filter(img, sig_lo, mode='nearest')
            - ndi.gaussian_filter(img, sig_hi, mode='nearest'))


# ----------------------------------------------------------------------------
# Shifts between two images
# ----------------------------------------------------------------------------
def phase_correlation(a, b):
    """
    Return the shift of b against a by FFT phase correlation.

    A Hann window tapers both images; the sub-pixel position is a parabola
    through the peak and its neighbours on each axis. Good as a starting
    value; use patch_shift or refined_shift for an accurate one.

    Parameters
    ----------
    a, b : (n0, n1) array_like
        Images of the same shape.

    Returns
    -------
    s : (2,) ndarray
        Shift [pixels] with b(x) ~ a(x - s).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    cps = np.fft.rfft2(b*win)*np.conj(np.fft.rfft2(a*win))
    cps /= np.abs(cps) + 1e-9                  # keep only the phase
    cc = np.fft.irfft2(cps, a.shape)
    k = np.unravel_index(np.argmax(cc), cc.shape)
    s = np.array(k, dtype=float)
    for ax in (0, 1):
        n = cc.shape[ax]
        i = list(k)
        i[ax] = (k[ax] - 1) % n
        c_m = cc[tuple(i)]
        i[ax] = (k[ax] + 1) % n
        c_p = cc[tuple(i)]
        den = c_m - 2*cc[k] + c_p
        if den != 0:
            s[ax] += 0.5*(c_m - c_p)/den
        if s[ax] > n/2:                        # wrap-around: negative shift
            s[ax] -= n
    return s


def _upsampled_dft(X, n_out, up, offsets):
    """Cross correlation X (frequency domain) on an up-sampled n_out x n_out
    grid around offsets [1]."""
    out = X
    for ax, (n, off) in enumerate(zip(X.shape, offsets)):
        freqs = np.fft.ifftshift(np.arange(n)) - n//2
        grid = (np.arange(n_out) - off)[:, np.newaxis]
        kern = np.exp(-2j*np.pi/(n*up)*grid*freqs[np.newaxis, :])
        out = np.tensordot(kern, out, axes=(1, ax))
        out = np.moveaxis(out, 0, ax)
    return out


def patch_shift(a, b, max_shift, up=50, window=True):
    """
    Return the sub-pixel shift between two patches by cross correlation.

    The integer peak of the cross correlation is refined on a DFT
    up-sampled by up around it [1] (as skimage's phase_cross_correlation
    with normalization=None). The patches are tapered with a Hann window
    first; otherwise their borders, which do not move, pull the estimate
    towards 0. A small bias towards 0 remains: refined_shift iterates it
    away.

    Parameters
    ----------
    a, b : (n0, n1) array_like
        Patches of the same shape.
    max_shift : float
        Largest accepted shift per axis [pixels].
    up : int, optional
        Up-sampling factor (precision 1/up pixel). Default is 50.
    window : bool, optional
        Taper with a Hann window. Default is True.

    Returns
    -------
    s : (2,) ndarray or None
        Shift [pixels] with b(x) ~ a(x - s); None if the integer peak is
        max_shift or more from 0 on either axis.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a - a.mean()
    b = b - b.mean()
    if window:
        win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
        a, b = a*win, b*win
    X = np.fft.fft2(b)*np.conj(np.fft.fft2(a))
    xc = np.abs(np.fft.ifft2(X))
    s = np.array(np.unravel_index(np.argmax(xc), xc.shape), dtype=float)
    shape = np.array(a.shape)
    s = np.where(s > shape//2, s - shape, s)
    if np.any(np.abs(s) >= max_shift):
        return None
    n_out = int(np.ceil(up*1.5))
    centre = n_out//2
    cc = np.abs(_upsampled_dft(np.conj(X), n_out, up, centre - s*up))
    k = np.array(np.unravel_index(np.argmax(cc), cc.shape), dtype=float)
    return s + (k - centre)/up


def refined_shift(a, b, i0, j0, size, max_shift, n_iter=4, tol=0.01):
    """
    Return the shift of one patch of b against the same patch of a,
    iterated to remove the bias of a windowed correlation.

    The patch of b is moved back by the current estimate (cubic spline
    from a margin around it) and the remainder measured again with
    patch_shift, until a step is below tol.

    Parameters
    ----------
    a, b : (n0, n1) array_like
        Whole images of the same shape.
    i0, j0 : int
        Corner of the patch (axis 0, axis 1) [index].
    size : int or (2,) tuple of int
        Patch size per axis [pixels].
    max_shift : float
        Largest accepted shift per axis [pixels].
    n_iter : int, optional
        Most measurements. Default is 4.
    tol : float, optional
        Stop when a step is below this [pixels]. Default is 0.01.

    Returns
    -------
    s : (2,) ndarray or None
        Shift [pixels] with b(x) ~ a(x - s) in the patch; None if it
        reaches max_shift or the patch of a has non-finite values.
    """
    n0, n1 = (size, size) if np.isscalar(size) else size
    pa = a[i0:i0 + n0, j0:j0 + n1]
    if not np.all(np.isfinite(pa)):
        return None
    m = int(np.ceil(max_shift)) + 3
    nb0, nb1 = b.shape
    lo0, lo1 = max(i0 - m, 0), max(j0 - m, 0)
    big = np.asarray(b[lo0:min(i0 + n0 + m, nb0),
                       lo1:min(j0 + n1 + m, nb1)], dtype=np.float64)
    if not np.all(np.isfinite(big)):
        big = np.where(np.isfinite(big), big, np.nanmean(big))
    o0, o1 = i0 - lo0, j0 - lo1
    s = np.zeros(2)
    g0, g1 = np.mgrid[0:n0, 0:n1].astype(np.float64)
    for it in range(n_iter):
        if it == 0:
            pb = big[o0:o0 + n0, o1:o1 + n1]
        else:
            pb = ndi.map_coordinates(big, [g0 + o0 + s[0], g1 + o1 + s[1]],
                                     order=3, mode='nearest')
        ds = patch_shift(pa, pb, max_shift)
        if ds is None:
            return None
        s = s + ds
        if np.any(np.abs(s) >= max_shift):
            return None
        if np.max(np.abs(ds)) < tol:
            break
    return s


def masked_ncc(a, mask_a, b, mask_b, min_overlap=0.2):
    """
    Return the normalised cross correlation of two masked images for every
    integer shift.

    Only pixels valid in both images at a given shift enter its NCC, so
    masked regions (outside the field, bad pixels) do not bias it.

    Parameters
    ----------
    a, b : (n0, n1) array_like
        Images of the same shape.
    mask_a, mask_b : (n0, n1) bool array_like
        True for valid pixels.
    min_overlap : float, optional
        Shifts whose overlap is below this fraction of the image get NCC
        -1. Default is 0.2.

    Returns
    -------
    ncc : (2*n0, 2*n1) ndarray
        ncc[k0, k1] is the NCC at shift s = (k0, k1), b(x) ~ a(x - s);
        negative shifts wrap (index k means k - 2*n for k > n). -1 where
        undefined.
    n_overlap : (2*n0, 2*n1) ndarray
        Number of pixels valid in both images at each shift.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask_a = np.asarray(mask_a, dtype=bool)
    mask_b = np.asarray(mask_b, dtype=bool)
    n0, n1 = a.shape
    shape = (2*n0, 2*n1)
    a0, b0 = np.where(mask_a, a, 0.0), np.where(mask_b, b, 0.0)

    def f(x):
        return np.fft.rfft2(x, shape)

    def corr(X, Y):
        return np.fft.irfft2(X.conj()*Y, shape)

    FA, FA2, FmA = f(a0), f(a0**2), f(mask_a.astype(float))
    FB, FB2, FmB = f(b0), f(b0**2), f(mask_b.astype(float))
    N = corr(FmA, FmB)
    SA, SB = corr(FA, FmB), corr(FmA, FB)
    SAB, SAA, SBB = corr(FA, FB), corr(FA2, FmB), corr(FmA, FB2)
    with np.errstate(divide='ignore', invalid='ignore'):
        num = SAB - SA*SB/N
        den = np.sqrt((SAA - SA**2/N)*(SBB - SB**2/N))
        ncc = num/den
    ncc[(N < min_overlap*n0*n1) | ~np.isfinite(ncc)] = -1
    return ncc, N


def profile_shift(pa, pb, s0=0.0, search=6.0, edge=4):
    """
    Return the shift between two 1-D profiles by normalised correlation.

    Integer shifts within s0 +- search are tried; the best is refined by
    a bounded search with cubic-spline resampling of pa.

    Parameters
    ----------
    pa, pb : (n,) array_like
        Reference and moved profile.
    s0 : float, optional
        Expected shift [samples]. Default is 0.
    search : float, optional
        Half-width of the search [samples]. Default is 6.
    edge : int, optional
        Samples left out at each end. Default is 4.

    Returns
    -------
    s : float or None
        Shift with pb(v) ~ pa(v - s); None without a usable overlap (at
        least 20 samples and a positive correlation).
    ncc : float
        Normalised correlation at s.
    """
    pa = np.asarray(pa, dtype=float)
    pb = np.asarray(pb, dtype=float)
    n = pa.size
    grid = np.arange(n, dtype=np.float64)

    def ncc(s):
        v = grid[(grid >= edge + max(s, 0)) & (grid <= n - 1 - edge
                                                 + min(s, 0))]
        if v.size < 20:
            return -1.0
        x = ndi.map_coordinates(pa, [v - s], order=3, mode="nearest")
        y = pb[v.astype(int)]
        x, y = x - x.mean(), y - y.mean()
        return float((x*y).sum()/(np.sqrt((x*x).sum()*(y*y).sum())
                                  + 1e-30))

    ss = np.arange(np.floor(s0 - search), np.ceil(s0 + search) + 1)
    vals = np.array([ncc(s) for s in ss])
    k = int(np.argmax(vals))
    if vals[k] <= 0:
        return None, float(vals[k])
    r = minimize_scalar(lambda s: -ncc(s), bounds=(ss[k] - 1, ss[k] + 1),
                        method="bounded", options=dict(xatol=1e-3))
    return float(r.x), float(-r.fun)
