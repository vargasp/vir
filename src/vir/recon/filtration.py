"""
Ramp filters, frequency windows and sinogram filtering for filtered back
projection.

Variables
---------
Stems and affixes follow the package variable library (sino, nu, du).
Symbols used only here:

    H                 (n_f,)      filter in the frequency domain
    f                 (n_f,)      frequencies [cycles/length], or
                                  [cycles/rad] for a curved detector
    n_fft             int         FFT length after zero padding
    cutoff            float       cutoff as a fraction of the sampling
                                  frequency 1/du (0.5 = Nyquist)
    f_c               float       cutoff frequency, cutoff/du
    filter_type       str         window name (see window_filter)
    curved            bool        equiangular (curved) detector: du is the
                                  angle between bins [rad]

Conventions
-----------
H approximates |f| (Kak and Slaney's band-limited ramp). filter_sino
multiplies by 2*H, so that a parallel-beam reconstruction over 2*pi is
f = pi/(2*na) * sum of the back-projected filtered views, the same factor
for 2*pi and pi coverage (see vir.recon.fbp).

For a curved (equiangular) detector the real-space kernel uses
sin(k*du) in place of k*du (Kak and Slaney, ch. 3, equiangular rays),
which folds the (gamma/sin gamma)^2 weight into the filter.
"""

import numpy as np

WINDOWS = ("ramp", "ram-lak", "hann", "hamming", "blackman", "shepp-logan",
           "cosine", "gaussian")


def _fft_length(nu, zero_pad):
    """Return the FFT length: the next power of 2 >= 2*nu if zero_pad."""
    if zero_pad:
        return int(2**np.ceil(np.log2(2*nu)))
    return nu


def ramp_filter(nu, du=1.0, cutoff=0.5, zero_pad=True, half_spectrum=True,
                real_space=True, return_freq=False, curved=False):
    """
    Return a ramp (Ram-Lak) filter H(f) ~ |f| for filtered back projection.

    Parameters
    ----------
    nu : int
        Number of detector bins.
    du : float, optional
        Bin spacing [length], or [rad] if curved. Default is 1.
    cutoff : float, optional
        Cutoff as a fraction of the sampling frequency 1/du; 0.5 (default)
        is the Nyquist frequency.
    zero_pad : bool, optional
        Pad to the next power of 2 >= 2*nu, which avoids wrap-around in the
        convolution. Default is True.
    half_spectrum : bool, optional
        Return the non-negative half (for rfft). Default is True.
    real_space : bool, optional
        Build the filter from the sampled real-space kernel (True, default)
        or as |f| directly in the frequency domain.
    return_freq : bool, optional
        Also return the frequencies. Default is False.
    curved : bool, optional
        Equiangular detector kernel; needs real_space. Default is False.

    Returns
    -------
    H : (n_fft//2 + 1,) or (n_fft,) ndarray
        Filter [1/length] (or [1/rad]).
    f : ndarray
        Frequencies [cycles/length], only if return_freq.

    Raises
    ------
    ValueError
        If curved is set without real_space.
    """
    if curved and not real_space:
        raise ValueError("curved=True needs real_space=True")
    n_fft = _fft_length(nu, zero_pad)
    if half_spectrum:
        f = np.fft.rfftfreq(n_fft, d=du)
    else:
        f = np.fft.fftfreq(n_fft, d=du)

    if real_space:
        # Kernel h[k] in FFT order [0, 1, ..., n/2, -n/2 + 1, ..., -1]:
        # h[0] = 1/(4 du^2), h[odd k] = -1/(pi^2 x_k^2), h[even k] = 0,
        # with x_k = k*du (flat) or sin(k*du) (curved)
        k = np.fft.fftfreq(n_fft, d=1.0/n_fft)
        x_k = np.sin(k*du) if curved else k*du
        h = np.zeros(n_fft)
        h[0] = 1.0/(4.0*du**2)
        h[1::2] = -1.0/(np.pi**2*x_k[1::2]**2)
        if half_spectrum:
            H = du*np.real(np.fft.rfft(h))    # du: sum -> integral
        else:
            H = du*np.real(np.fft.fft(h))
    else:
        H = np.abs(f)

    H[np.abs(f) > cutoff/du] = 0.0
    if return_freq:
        return H, f
    return H


def window_filter(H, f, du=1.0, filter_type="ramp", cutoff=0.5, sigma=0.5):
    """
    Return a ramp filter multiplied by a frequency window.

    Parameters
    ----------
    H : (n_f,) array_like
        Ramp filter at frequencies f [1/length].
    f : (n_f,) array_like
        Frequencies [cycles/length].
    du : float, optional
        Bin spacing [length]; the cutoff frequency is f_c = cutoff/du.
        Default is 1.
    filter_type : str, optional
        "ramp" or "ram-lak" (no window, default), "hann", "hamming",
        "blackman", "shepp-logan" (sinc(f/(2 f_c)), not 0 at f_c),
        "cosine" or "gaussian" (exp(-f^2/(2 sigma^2)), no hard cutoff).
    cutoff : float, optional
        Cutoff as a fraction of 1/du. Default is 0.5 (Nyquist).
    sigma : float, optional
        Gaussian width [cycles/length]. Default is 0.5.

    Returns
    -------
    H_w : (n_f,) ndarray
        Windowed filter.

    Raises
    ------
    ValueError
        For an unknown filter_type.
    """
    H = np.asarray(H, dtype=float)
    f = np.asarray(f, dtype=float)
    if filter_type not in WINDOWS:
        raise ValueError(f"filter_type {filter_type!r}: expected one of "
                         f"{WINDOWS}")
    if filter_type in ("ramp", "ram-lak"):
        return H.copy()

    f_c = cutoff/du
    f_n = f/f_c                       # frequency relative to the cutoff
    inside = np.abs(f) <= f_c
    W = np.zeros_like(f)
    if filter_type == "hann":
        W[inside] = 0.5 + 0.5*np.cos(np.pi*f_n[inside])
    elif filter_type == "hamming":
        W[inside] = 0.54 + 0.46*np.cos(np.pi*f_n[inside])
    elif filter_type == "blackman":
        W[inside] = (0.42 + 0.5*np.cos(np.pi*f_n[inside])
                     + 0.08*np.cos(2*np.pi*f_n[inside]))
    elif filter_type == "shepp-logan":
        W[inside] = np.sinc(f_n[inside]/2)      # np.sinc(x) = sin(pi x)/(pi x)
    elif filter_type == "cosine":
        W[inside] = np.cos(np.pi*f_n[inside]/2)
    else:                                       # gaussian
        W = np.exp(-0.5*(f/sigma)**2)
    return H*W


def filter_sino(sino, du=1.0, filter_type="ramp", cutoff=0.5, sigma=0.5,
                real_space=True, curved=False):
    """
    Return a sinogram filtered along its detector (last) axis.

    Parameters
    ----------
    sino : (..., nu) array_like
        Projections; filtering is along the last axis.
    du : float, optional
        Bin spacing [length], or [rad] if curved. Default is 1.
    filter_type : str or None, optional
        Window, as in window_filter; None returns the sinogram unchanged.
        Default is "ramp".
    cutoff, sigma : float, optional
        As in window_filter.
    real_space, curved : bool, optional
        As in ramp_filter.

    Returns
    -------
    sino_f : (..., nu) ndarray
        Sinogram convolved with 2*H (float64).

    Notes
    -----
    The detector axis is zero-padded to the next power of 2 >= 2*nu. The
    factor 2 makes the back-projection scale pi/(2*na) for both pi and
    2*pi coverage (see the module notes).
    """
    sino = np.asarray(sino, dtype=float)
    if filter_type is None:
        return sino.copy()
    nu = sino.shape[-1]
    n_fft = _fft_length(nu, True)
    H, f = ramp_filter(nu, du=du, cutoff=cutoff, zero_pad=True,
                       half_spectrum=True, real_space=real_space,
                       return_freq=True, curved=curved)
    H = window_filter(H, f, du=du, filter_type=filter_type, cutoff=cutoff,
                      sigma=sigma)
    sino_ft = np.fft.rfft(sino, n=n_fft, axis=-1)
    sino_ft *= 2.0*H
    return np.fft.irfft(sino_ft, n=n_fft, axis=-1)[..., :nu]
