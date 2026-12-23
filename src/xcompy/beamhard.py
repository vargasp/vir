"""
Water beam-hardening correction (Hsieh, Computed Tomography, 2nd ed.,
section 7.6.2): map polychromatic line integrals to the monochromatic line
integrals of water at the spectrum's effective energy.

Variables
---------
Symbols of xcompy.attenuation and xcompy.spectrum plus:

    line_ints     (...)      measured (polychromatic) line integrals
    path_lengths  (n_p,)     water path lengths of a calibration object [cm]
    mu_eff        float      water's linear attenuation at the effective
                             energy [1/cm]
    weights       (n_e,)     detector weight per bin: absorption probability,
                             times energy for energy-integrating detectors
    coefs         (3,)       quadratic coefficients, highest power first

Conventions
-----------
Water is H2O at 1 g/cm^3, so its mass and linear attenuation are equal in
value.
"""

import numpy as np
from scipy.interpolate import interp1d

from xcompy.attenuation import mass_atten


def _poly_lengths(e_arr, counts, path_lengths, mu_eff, weights=1.0):
    """Water lengths that would give the measured polychromatic signal."""
    mu = mass_atten("H2O", e_arr)
    w = counts*weights
    signal = np.exp(-np.outer(path_lengths, mu)) @ w
    return -np.log(signal/w.sum())/mu_eff


def water_mu_eff(e_arr, counts):
    """
    Return water's linear attenuation at a spectrum's effective energy.

    Parameters
    ----------
    e_arr : (n_e,) array_like
        Bin energies [keV].
    counts : (n_e,) array_like
        Photons per bin.

    Returns
    -------
    mu_eff : float
        [1/cm]
    """
    e_eff = np.average(e_arr, weights=counts)
    return float(mass_atten("H2O", e_eff)[0])


def beamhard_coefs(e_arr, counts, path_lengths, mu_eff=None, weights=1.0):
    """
    Return the quadratic that maps polychromatic to true water lengths.

    Parameters
    ----------
    e_arr : (n_e,) array_like
        Bin energies [keV].
    counts : (n_e,) array_like
        Photons per bin.
    path_lengths : (n_p,) array_like
        True water path lengths of a calibration object [cm], for example
        the chords of a water cylinder from vir.analytic_sino.
    mu_eff : float, optional
        Water's linear attenuation at the effective energy [1/cm]. Default
        is water_mu_eff(e_arr, counts).
    weights : float or (n_e,) array_like, optional
        Detector weight per bin. Default is 1 (photon counting, ideal).

    Returns
    -------
    coefs : (3,) ndarray
        Coefficients c of L_true = c[0]*L_poly^2 + c[1]*L_poly + c[2].
    """
    mu_eff = water_mu_eff(e_arr, counts) if mu_eff is None else mu_eff
    path_lengths = np.asarray(path_lengths, dtype=float)
    poly = _poly_lengths(e_arr, counts, path_lengths, mu_eff, weights)
    return np.polyfit(poly, path_lengths, 2)


def beamhard_correct(line_ints, coefs, mu_eff):
    """
    Apply a quadratic water beam-hardening correction.

    Parameters
    ----------
    line_ints : array_like
        Measured line integrals (log-normalised projections).
    coefs : (3,) array_like
        From beamhard_coefs.
    mu_eff : float
        Water's linear attenuation at the effective energy [1/cm].

    Returns
    -------
    line_ints_c : ndarray
        Corrected line integrals.
    """
    lengths = np.asarray(line_ints)/mu_eff
    return mu_eff*np.polyval(coefs, lengths)


def beamhard_table_correct(line_ints, e_arr, counts, mu_eff=None,
                           max_length=80.0, n_lengths=1000):
    """
    Correct line integrals with a look-up table instead of a quadratic.

    Parameters
    ----------
    line_ints : array_like
        Measured line integrals; negative values are clipped to 0.
    e_arr : (n_e,) array_like
        Bin energies [keV].
    counts : (n_e,) array_like
        Photons per bin.
    mu_eff : float, optional
        Water's linear attenuation at the effective energy [1/cm]. Default
        is water_mu_eff(e_arr, counts).
    max_length : float, optional
        Longest water path in the table [cm]. Default is 80.
    n_lengths : int, optional
        Table size. Default is 1000.

    Returns
    -------
    line_ints_c : ndarray
        Corrected line integrals.
    """
    mu_eff = water_mu_eff(e_arr, counts) if mu_eff is None else mu_eff
    lengths = np.linspace(0.0, max_length, n_lengths)
    poly = _poly_lengths(e_arr, counts, lengths, mu_eff)
    table = interp1d(poly*mu_eff, lengths*mu_eff)
    return table(np.clip(line_ints, 0.0, None))
