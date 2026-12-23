"""
X-ray spectra: a Spectrum class built from energies and counts, filtering
through materials, effective energy, and the spectra shipped with xcompy.

Variables
---------
Symbols of xcompy.attenuation (e_arr, mu_rho, rho, material) plus:

    e_samp      (n_s,)    energies at which the spectrum is sampled [keV]
    c_samp      (n_s,)    counts at those energies: per sample when the
                          energies are evenly spaced, per keV otherwise
    e_arr       (n_e,)    energy of each bin [keV]
    counts      (n_e,)    photons in each bin
    w_arr       (n_e,)    counts/n_photons: bin weights summing to 1
    n_photons   float     total photons
    thickness   float     filter thickness [cm]

Conventions
-----------
Evenly sampled spectra are used as given: each sample is a bin. Unevenly
sampled spectra are treated as a density (counts per keV) and binned
between neighbouring samples (bin energy at the midpoint, counts from the
trapezoid rule). Totals are sums over bins.
"""

import csv
from pathlib import Path

import numpy as np

from xcompy.attenuation import linear_atten, mass_atten

SPECTRA = Path(__file__).parent / "data" / "spectra"


def spectrum_names():
    """
    Return the names of the spectra shipped in data/spectra.

    Returns
    -------
    names : list of str
    """
    return sorted(p.stem for p in SPECTRA.glob("*.csv"))


def load_spectrum(name):
    """
    Return a spectrum shipped with xcompy.

    Parameters
    ----------
    name : str
        One of spectrum_names(): "Boone120kV", "spec80", "spec120",
        "spec140".

    Returns
    -------
    e_samp : (n_s,) ndarray
        Energies [keV].
    c_samp : (n_s,) ndarray
        Counts at each energy.

    Raises
    ------
    KeyError
        If there is no spectrum of that name.
    """
    path = SPECTRA / f"{name}.csv"
    if not path.is_file():
        raise KeyError(f"spectrum {name!r}; known: "
                       f"{', '.join(spectrum_names())}")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]
    data = np.array(rows, dtype=float)
    return data[:, 0], data[:, 1]


class Spectrum:
    """
    X-ray spectrum: photons per energy bin.

    Parameters
    ----------
    e_samp : array_like
        Energies [keV], increasing.
    c_samp : array_like
        Counts at each energy: per sample if the energies are evenly
        spaced, per keV otherwise.
    n_photons : float, optional
        Scale the spectrum to this total. Default is its own total.

    Attributes
    ----------
    e_samp, c_samp : ndarray
        The samples as given (c_samp scaled to n_photons).
    uniform : bool
        True if the samples are evenly spaced.
    e_arr : (n_e,) ndarray
        Bin energies [keV].
    counts : (n_e,) ndarray
        Photons per bin.
    w_arr : (n_e,) ndarray
        counts/n_photons.
    n_photons : float
        Total photons.

    Examples
    --------
    >>> spec = Spectrum(*load_spectrum("spec120"))
    >>> spec.filter("Al", 0.25)
    >>> spec.e_eff()
    """

    def __init__(self, e_samp, c_samp, n_photons=None):
        self.e_samp = np.atleast_1d(np.asarray(e_samp, dtype=float))
        self.c_samp = np.atleast_1d(np.asarray(c_samp, dtype=float))
        self._set_bins(n_photons)

    @classmethod
    def from_name(cls, name, n_photons=None):
        """Return a Spectrum of a shipped spectrum (see load_spectrum)."""
        return cls(*load_spectrum(name), n_photons=n_photons)

    @classmethod
    def mono(cls, energy, n_photons=1e8):
        """Return a single-energy spectrum: energy [keV], n_photons."""
        return cls([energy], [n_photons])

    def _samples_total(self):
        """Total of the samples: a sum, or the trapezoid rule if uneven."""
        if self.uniform:
            return self.c_samp.sum()
        return np.trapezoid(self.c_samp, x=self.e_samp)

    def _set_bins(self, n_photons=None):
        """Bin the samples and scale them to n_photons."""
        de = np.diff(self.e_samp)
        self.uniform = de.size == 0 or bool(np.allclose(de, de[0]))
        total = self._samples_total()
        if n_photons is not None:
            self.c_samp = self.c_samp/total*n_photons
            total = n_photons

        if self.uniform:
            self.e_arr = self.e_samp.copy()
            self.w_arr = self.c_samp/self.c_samp.sum()
        else:
            self.e_arr = 0.5*(self.e_samp[1:] + self.e_samp[:-1])
            bins = 0.5*(self.c_samp[1:] + self.c_samp[:-1])*de
            self.w_arr = bins/bins.sum()
        self.n_photons = float(total)
        self.counts = self.w_arr*self.n_photons

    def e_eff(self):
        """
        Return the effective (mean) energy.

        Returns
        -------
        e_eff : float
            Count-weighted mean bin energy [keV].
        """
        return float(np.average(self.e_arr, weights=self.w_arr))

    def mass_atten_eff(self, material="H2O"):
        """
        Return a material's mass attenuation at the effective energy.

        Parameters
        ----------
        material : str, optional
            As in xcompy.mass_atten. Default is "H2O".

        Returns
        -------
        mu_rho : float
            [cm^2/g]
        """
        return float(mass_atten(material, self.e_eff())[0])

    def filter(self, material, thickness, rho=None, normalize=True):
        """
        Filter the spectrum through a slab of material, in place.

        Parameters
        ----------
        material : str
            As in xcompy.mass_atten.
        thickness : float
            Slab thickness [cm].
        rho : float, optional
            Density [g/cm^3]. Default is the density in materials.csv.
        normalize : bool, optional
            If True (default), keep n_photons and change only the shape;
            if False, n_photons drops to the transmitted total.
        """
        mu = linear_atten(material, self.e_arr, rho)
        counts = self.counts*np.exp(-mu*thickness)
        total = counts.sum()
        if normalize:
            self.counts = counts/total*self.n_photons
        else:
            self.counts = counts
            self.n_photons = float(total)
        self.w_arr = self.counts/self.n_photons

    def resample(self, e_samp):
        """
        Resample the original samples onto new energies, in place.

        The spectrum is re-binned from its samples, so an earlier filter is
        not carried over; n_photons is kept.

        Parameters
        ----------
        e_samp : array_like
            New sample energies [keV]; 0 outside the old range.
        """
        e_samp = np.asarray(e_samp, dtype=float)
        self.c_samp = np.interp(e_samp, self.e_samp, self.c_samp, left=0.0,
                                right=0.0)
        self.e_samp = e_samp
        self._set_bins(self.n_photons)
