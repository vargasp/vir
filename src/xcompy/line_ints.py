"""
Polychromatic line integrals: from material path lengths to energy-resolved
line integrals, transmitted counts, and the log-normalised measurement of
a polychromatic beam, with optional Poisson noise.

Variables
---------
Symbols of xcompy.attenuation and xcompy.spectrum plus:

    lengths       (..., n_mat) or (...)   path length through each material
                                          [cm]
    mu            (n_mat, n_e) or (n_e,)  linear attenuation [1/cm]
    line_ints_e   (..., n_e)              line integral at each energy
    line_ints     (...)                   line integral (log-normalised)
    trans         (...)                   transmitted counts
    weights       (n_e,)                  detector weight per bin
    n_real        int                     noise realisations
    rng           numpy Generator         random numbers for noise
"""

import numpy as np

from xcompy.attenuation import linear_atten


def energy_line_ints(lengths, mu):
    """
    Return line integrals at each energy from material path lengths.

    Parameters
    ----------
    lengths : (...) or (..., n_mat) array_like
        Path length through one material, or through each material [cm].
    mu : (n_e,) or (n_mat, n_e) array_like
        Linear attenuation of the material(s) at each energy [1/cm].

    Returns
    -------
    line_ints_e : (..., n_e) ndarray
        Sum over materials of length*mu at each energy.
    """
    lengths = np.asarray(lengths, dtype=float)
    mu = np.asarray(mu, dtype=float)
    if mu.ndim == 1:
        return lengths[..., np.newaxis]*mu
    return lengths @ mu


def mean_line_ints(line_ints_e, w_arr):
    """
    Return the spectrum-weighted mean of energy-resolved line integrals.

    This is the linear (no beam hardening) approximation of a
    polychromatic measurement; poly_line_ints gives the exact one.

    Parameters
    ----------
    line_ints_e : (..., n_e) array_like
        Line integral at each energy.
    w_arr : (n_e,) array_like
        Bin weights summing to 1 (Spectrum.w_arr).

    Returns
    -------
    line_ints : (...) ndarray
    """
    return np.asarray(line_ints_e) @ np.asarray(w_arr)


def poly_line_ints(line_ints_e, counts, weights=1.0, n_real=0, rng=None):
    """
    Return the measured (log-normalised) line integrals of a polychromatic
    beam, optionally with Poisson noise.

    Parameters
    ----------
    line_ints_e : (..., n_e) array_like
        Line integral at each energy.
    counts : (n_e,) array_like
        Incident photons per bin (Spectrum.counts).
    weights : float or (n_e,) array_like, optional
        Detector weight per bin: absorption probability (detector_efficiency)
        for photon counting, times energy for energy integrating. Default
        is 1.
    n_real : int, optional
        Number of Poisson noise realisations; 0 (default) is noiseless.
    rng : numpy.random.Generator, optional
        Random numbers for the noise. Default is a new default_rng().

    Returns
    -------
    line_ints : (...) or (n_real, ...) ndarray
        -log(sum(counts*exp(-line_ints_e)*weights)/sum(counts*weights)).
    """
    line_ints_e = np.asarray(line_ints_e, dtype=float)
    counts = np.asarray(counts, dtype=float)
    weights = np.broadcast_to(np.asarray(weights, dtype=float), counts.shape)
    i0 = np.sum(counts*weights)
    trans = np.exp(-line_ints_e)*weights

    if n_real == 0:
        return -np.log(trans @ counts/i0)
    rng = np.random.default_rng() if rng is None else rng
    noisy = rng.poisson(counts, size=(n_real,) + line_ints_e.shape)
    return -np.log(np.sum(noisy*trans, axis=-1)/i0)


def transmission(line_ints, counts):
    """
    Return transmitted counts.

    Parameters
    ----------
    line_ints : array_like
        Line integrals, (...) or (..., n_e).
    counts : float or (n_e,) array_like
        Incident photons (per bin).

    Returns
    -------
    trans : ndarray
        counts*exp(-line_ints).
    """
    return np.asarray(counts)*np.exp(-np.asarray(line_ints))


def line_ints_from_transmission(trans, i0):
    """
    Return line integrals from transmitted and incident counts.

    Parameters
    ----------
    trans : array_like
        Transmitted counts.
    i0 : float or array_like
        Incident counts, broadcastable to trans.

    Returns
    -------
    line_ints : ndarray
        -log(trans/i0). Where i0 is 0 the result is 0; where trans is 0 it
        is the largest finite value, -log of the smallest positive ratio.
    """
    trans, i0 = np.broadcast_arrays(np.asarray(trans, dtype=float),
                                    np.asarray(i0, dtype=float))
    ratio = np.divide(trans, i0, out=np.ones(trans.shape), where=i0 != 0)
    positive = ratio[ratio > 0]
    if positive.size:
        ratio = np.where(ratio > 0, ratio, positive.min())
    return -np.log(ratio)


def detector_efficiency(e_arr, material, thickness, rho=None):
    """
    Return the probability that a detector absorbs a photon.

    Parameters
    ----------
    e_arr : array_like
        Energies [keV].
    material : str
        Detector material, as in xcompy.mass_atten.
    thickness : float
        Detector thickness [cm].
    rho : float, optional
        Density [g/cm^3]. Default is the density in materials.csv.

    Returns
    -------
    eff : ndarray
        1 - exp(-mu*thickness).
    """
    return 1.0 - np.exp(-linear_atten(material, e_arr, rho)*thickness)


def mu_to_hu(mu, mu_water):
    """
    Return Hounsfield units.

    Parameters
    ----------
    mu : array_like
        Linear attenuation [1/cm].
    mu_water : float
        Water's linear attenuation at the same energy [1/cm].

    Returns
    -------
    hu : ndarray
        1000*(mu - mu_water)/mu_water.
    """
    return 1000.0*(np.asarray(mu) - mu_water)/mu_water
