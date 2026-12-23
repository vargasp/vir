"""Tests for xcompy against NIST XCOM values and simple identities."""

import numpy as np
import pytest

import xcompy as xc

# NIST XCOM total mass attenuation (with coherent) [cm^2/g]
NIST = [("H2O", 60.0, 0.2059), ("H2O", 100.0, 0.1707), ("Pb", 100.0, 5.549),
        ("Pb", 88.0, 1.910), ("Pb", 88.01, 7.683), ("Al", 30.0, 1.128),
        ("C", 1000.0, 0.06361)]


@pytest.mark.parametrize("material, energy, mu_rho", NIST)
def test_mass_atten_matches_nist(material, energy, mu_rho):
    assert xc.mass_atten(material, energy)[0] == pytest.approx(mu_rho,
                                                               rel=2e-3)


def test_names_formulas_and_mixtures_agree():
    e = np.linspace(20, 140, 13)
    water = xc.mass_atten("H2O", e)
    assert np.allclose(xc.mass_atten("water", e), water)
    assert np.allclose(xc.mass_atten("*water", e), water)
    assert np.allclose(xc.mass_atten("H2O(3)H2O(1)", e), water)
    assert np.allclose(xc.linear_atten("water", e), water)   # 1 g/cm^3


def test_parse_formula_fractional_and_repeated():
    z, w = xc.parse_formula("Lu1.8Y0.2SiO5")
    assert list(z) == [71, 39, 14, 8] and w.sum() == pytest.approx(1.0)
    z, w = xc.parse_formula("NH4MgPO4H12O6")       # H and O repeat
    assert len(z) == len(set(z)) == 5
    with pytest.raises(ValueError):
        xc.parse_formula("h2o")


def test_unknown_material_and_kind():
    with pytest.raises(KeyError):
        xc.material_density("unobtainium")
    with pytest.raises(ValueError):
        xc.element_cross_section(8, [60.0], kind="bogus")


@pytest.mark.parametrize("z", [1, 8, 29, 82, 92])
def test_cross_section_parts_add_up(z):
    e = np.logspace(0.01, 4.95, 2000)          # 1 keV to 89 MeV
    parts = sum(xc.element_cross_section(z, e, k)
                for k in ("coh", "incoh", "pe", "ppnuc", "ppelec"))
    assert np.allclose(parts, xc.element_cross_section(z, e), rtol=0.02)


def test_pair_production_threshold():
    assert xc.element_cross_section(82, [1000.0], "ppnuc")[0] == 0.0
    assert xc.element_cross_section(82, [2000.0], "ppnuc")[0] > 0.0


def test_water_energy_absorption_on_table():
    # the shipped table has 3 significant figures (NIST: 0.02546)
    assert xc.water_mass_energy_absorption(100.0)[0] == pytest.approx(
        0.0255)


# ---- spectra ----------------------------------------------------------
def test_shipped_spectra_load():
    assert xc.spectrum_names() == ["Boone120kV", "spec120", "spec140",
                                   "spec80"]
    e_s, c_s = xc.load_spectrum("spec120")
    assert e_s.shape == c_s.shape == (200,)
    with pytest.raises(KeyError):
        xc.load_spectrum("Accuray_detuned")


def test_spectrum_totals_and_filter():
    spec = xc.Spectrum.from_name("Boone120kV", n_photons=1e6)
    assert spec.counts.sum() == pytest.approx(1e6)
    e0 = spec.e_eff()
    spec.filter("Al", 0.5)
    assert spec.counts.sum() == pytest.approx(1e6)
    assert spec.e_eff() > e0                       # hardened
    spec.filter("Al", 0.5, normalize=False)
    assert spec.n_photons < 1e6


def test_uneven_spectrum_is_binned():
    spec = xc.Spectrum([10, 20, 40], [1.0, 1.0, 1.0])
    assert np.allclose(spec.e_arr, [15, 30])
    assert np.allclose(spec.w_arr, [1/3, 2/3])


def test_mono_spectrum():
    spec = xc.Spectrum.mono(60.0)
    assert spec.e_eff() == 60.0
    assert spec.mass_atten_eff() == pytest.approx(0.2059, rel=2e-3)


# ---- beam hardening and line integrals ---------------------------------
def test_mono_beam_needs_no_correction():
    spec = xc.Spectrum.mono(60.0)
    lengths = np.linspace(0, 30, 20)
    coefs = xc.beamhard_coefs(spec.e_arr, spec.counts, lengths)
    assert np.allclose(coefs, [0, 1, 0], atol=1e-8)


def test_beam_hardening_correction_restores_water_lengths():
    spec = xc.Spectrum.from_name("spec120")
    mu_eff = xc.water_mu_eff(spec.e_arr, spec.counts)
    lengths = np.linspace(0, 30, 40)
    mu = xc.linear_atten("water", spec.e_arr)
    measured = xc.poly_line_ints(xc.energy_line_ints(lengths, mu),
                                 spec.counts)
    assert not np.allclose(measured, lengths*mu_eff, atol=0.05)
    coefs = xc.beamhard_coefs(spec.e_arr, spec.counts, lengths, mu_eff)
    corrected = xc.beamhard_correct(measured, coefs, mu_eff)
    # a quadratic fits the curve to about 2% over 0 to 30 cm of water
    assert np.allclose(corrected, lengths*mu_eff, atol=0.2)
    table = xc.beamhard_table_correct(measured, spec.e_arr, spec.counts,
                                      mu_eff)
    assert np.allclose(table, lengths*mu_eff, atol=1e-3)


def test_poly_line_ints_mono_and_noise():
    mu = np.array([0.2])
    lengths = np.array([0.0, 1.0, 5.0])
    li = xc.poly_line_ints(xc.energy_line_ints(lengths, mu), [1e6])
    assert np.allclose(li, lengths*0.2)
    noisy = xc.poly_line_ints(xc.energy_line_ints(lengths, mu), [1e6],
                              n_real=4, rng=np.random.default_rng(0))
    assert noisy.shape == (4, 3)
    assert np.allclose(noisy, lengths*0.2, atol=0.01)


def test_transmission_round_trip_and_zeros():
    li = np.array([0.0, 0.5, 3.0])
    assert np.allclose(xc.line_ints_from_transmission(
        xc.transmission(li, 1e4), 1e4), li)
    out = xc.line_ints_from_transmission(np.array([0.0, 10.0, 5.0]),
                                         np.array([100.0, 100.0, 0.0]))
    assert out[2] == 0.0 and np.isfinite(out[0]) and out[0] >= out[1]


def test_detector_efficiency_and_hu():
    eff = xc.detector_efficiency([30.0, 140.0], "GOS", 0.05)
    assert 0 < eff[1] < eff[0] <= 1
    assert xc.mu_to_hu(0.2, 0.2) == 0.0
