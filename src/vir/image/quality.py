"""
Quality metrics of reconstructed slices that need no ground truth: edge
sharpness, negativity, histogram entropy and ring strength. They compare
reconstructions of the same data (rotation centre, geometry or filter
variants); the absolute values mean little on their own.

Variables
---------
Stems and affixes follow the package variable library (img). Symbols used
only here:

    frac      float     disc radius as a fraction of the image width
    top       float     fraction of strongest gradients averaged
    n_theta   int       angles of the polar resampling
    n_bins    int       histogram bins

Conventions
-----------
Metrics use a disc about the image centre ((n - 1)/2 on each axis) of
radius frac*min(nx, ny), which leaves out the corners outside the
reconstruction circle. They are unchanged by transposing or rotating the
image, so any 2-D layout works.
"""

import numpy as np
from scipy import ndimage as ndi


def _disc(shape, frac):
    """Return True inside the disc of radius frac*min(shape) (strict)."""
    n0, n1 = shape
    x = np.arange(n0)[:, np.newaxis] - (n0 - 1)/2.0
    y = np.arange(n1)[np.newaxis, :] - (n1 - 1)/2.0
    return x**2 + y**2 < (frac*min(n0, n1))**2


def sharpness(img, sigma=1.5, top=0.01, frac=0.45):
    """
    Return the edge sharpness of a slice.

    The mean of the strongest top fraction of gradient magnitudes of the
    lightly smoothed slice, over its 5-95 percentile spread, inside the
    disc. A wrong rotation centre blurs and doubles edges, which lowers
    the strongest gradients; smoothing and the top selection keep noise
    from dominating. Higher is sharper.

    Parameters
    ----------
    img : (nx, ny) array_like
        Slice.
    sigma : float, optional
        Gaussian smoothing [pixels]. Default is 1.5.
    top : float, optional
        Fraction of gradients averaged. Default is 0.01.
    frac : float, optional
        Disc radius / image width. Default is 0.45.

    Returns
    -------
    float
    """
    sm = ndi.gaussian_filter(np.asarray(img, dtype=np.float32), sigma)
    disc = _disc(sm.shape, frac)
    g0, g1 = np.gradient(sm)
    g = np.sqrt(g0**2 + g1**2)[disc]
    k = max(1, int(top*g.size))
    edge = np.partition(g, g.size - k)[-k:].mean()
    q = np.percentile(sm[disc], [5, 95])
    return float(edge/(q[1] - q[0] + 1e-20))


def negativity(img, frac=0.4):
    """
    Return the negative mass of a slice over its total absolute mass,
    inside the disc. Attenuation is never negative, so lower is better.

    Parameters
    ----------
    img : (nx, ny) array_like
        Slice.
    frac : float, optional
        Disc radius / image width. Default is 0.4.

    Returns
    -------
    float
        In [0, 1].
    """
    img = np.asarray(img)
    d = img[_disc(img.shape, frac)]
    return float(-d[d < 0].sum()/(np.abs(d).sum() + 1e-30))


def histogram_entropy(img, frac=0.4, n_bins=256):
    """
    Return the entropy of the value histogram inside the disc [nats].
    Artefacts spread the values, so lower is better.

    Parameters
    ----------
    img : (nx, ny) array_like
        Slice.
    frac : float, optional
        Disc radius / image width. Default is 0.4.
    n_bins : int, optional
        Histogram bins. Default is 256.

    Returns
    -------
    float
    """
    img = np.asarray(img)
    h, _ = np.histogram(img[_disc(img.shape, frac)], n_bins)
    pr = h[h > 0]/h.sum()
    return float(-np.sum(pr*np.log(pr)))


def ring_level(img, n_theta=720, width=15):
    """
    Return the ring strength of a slice and its radial ring profile.

    The slice is averaged over angle about its centre (rings add up around
    the circle, the sample does not), the profile is detrended with a
    running median, and the strength is its RMS for 5 < r < 0.9*R,
    R = half the width.

    Parameters
    ----------
    img : (n, n) array_like
        Slice.
    n_theta : int, optional
        Angles of the polar resampling. Default is 720.
    width : int, optional
        Running-median width [pixels]. Default is 15.

    Returns
    -------
    level : float
        RMS of the detrended profile.
    profile : (R,) ndarray
        Detrended angular mean at r = 0, 1, ..., R - 1 [pixels].
    """
    img = np.asarray(img)
    n = img.shape[-1]
    c = (n - 1)/2.0
    R = int(0.5*n)
    r = np.arange(R, dtype=np.float32)
    th = np.linspace(0, 2*np.pi, n_theta, endpoint=False, dtype=np.float32)
    rr, tt = np.meshgrid(r, th)
    pol = ndi.map_coordinates(img, [c + rr*np.sin(tt), c + rr*np.cos(tt)],
                              order=1, mode="nearest")
    prof = pol.mean(0)
    hp = prof - ndi.median_filter(prof, width, mode="nearest")
    sel = (r > 5) & (r < 0.9*R)
    x = hp[sel].astype(np.float64)
    level = float(np.sqrt(np.mean(x*x))) if x.size else float("nan")
    return level, hp
