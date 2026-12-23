# xcompy migration notes

This file lists every change made to xcompy in the 2026 reset. xcompy was
one module (`xcompy.py`) for NIST XCOM attenuation. It is now a flat
package that also holds the x-ray spectra, beam-hardening correction and
polychromatic line-integral code that used to be in `vir.processing`.

Read the **behaviour changes** first: they alter results without raising an
error. No compatibility aliases are kept; an old name raises
`AttributeError`, and the tables below say what replaces it.

- [Calling](#calling)
- [Behaviour changes](#behaviour-changes)
- [xcompy.py -> xcompy.attenuation](#xcompypy---xcompyattenuation)
- [vir.processing.spectrums -> xcompy.spectrum](#virprocessingspectrums---xcompyspectrum)
- [vir.processing.beamhard -> xcompy.beamhard](#virprocessingbeamhard---xcompybeamhard)
- [vir.processing.sino_tools -> xcompy.line_ints](#virprocessingsino_tools---xcompyline_ints)
- [Data files](#data-files)

## Calling

```python
import xcompy as xc

xc.mass_atten("H2O", [60, 80, 100])         # [cm^2/g], energies in keV
xc.linear_atten("bone", e_arr)               # [1/cm], density from table
spec = xc.Spectrum.from_name("spec120")
spec.filter("Al", 0.25)
xc.poly_line_ints(xc.energy_line_ints(lengths, mu), spec.counts)
```

Every public name is at the top level (`xc.<name>`); the modules
`xcompy.attenuation`, `xcompy.spectrum`, `xcompy.beamhard` and
`xcompy.line_ints` hold them. xcompy depends only on numpy and scipy and
does not import vir.

## Behaviour changes

1. **Energies are keV everywhere.** `elematten` and `gridenergies` used eV;
   `element_cross_section` and `grid_energies` use keV. The other old
   functions already used keV.
2. **Fractional formulas are now right.** The old parser dropped the
   fraction in counts such as `Lu1.8Y0.2SiO5`. LYSO at 60 keV was 2.1233
   cm²/g and is now 2.5511 cm²/g. Integer formulas are unchanged.
3. **Pair production (`"ppnuc"`, `"ppelec"`) is fixed.** The old code
   multiplied by the threshold factor (1 - E_th/E)³ where XCOM divides by
   it, and interpolated against E instead of ln E. Values near the
   thresholds (1.022 and 2.044 MeV) were wrong by orders of magnitude: Pb
   `ppelec` just above 2.044 MeV was 9.4e3 barn, now 4.4e-6 barn. The
   `"total"` cross section never used these values and is unchanged, so
   CT-energy results are not affected.
4. **Avogadro's number** is 6.02214076e23 (was 6.022e23): attenuations
   rise by about 4e-5 relative.
5. **Water mass energy absorption** (`getEnergyTransfer`, now
   `water_mass_energy_absorption`) interpolates log-log instead of
   linearly. Values on table energies are the same; between them they
   differ by up to 22 %.
6. **Spectra are kept whole.** The old `Spectrum` tested even spacing with
   exact float equality, so the shipped 1 keV spectra counted as uneven:
   they were re-binned between samples and the end rows were lost. The
   test now uses `np.allclose`. Effective energies move slightly:
   spec80 30.830 -> 30.754 keV, spec120 42.782 -> 42.746 keV, spec140
   47.837 -> 47.808 keV.
7. **`Spectrum.filter` totals with a sum**, not `np.trapz`, so counts stay
   counts per bin. `normalize=False` now sets `n_photons` to the summed
   transmitted counts.
8. **Polychromatic line integrals use sums**, not `np.trapz` over energy
   (which is removed from NumPy). For the evenly binned spectra the
   results agree to 4e-16.
9. **`line_ints_from_transmission` zeros.** Where the transmitted count is
   0, the old code put in the second-smallest *count*; the new code uses
   the smallest positive *ratio*, giving the largest finite line
   integral. Where i0 is 0 the result is still 0.
10. **Beam-hardening calibration lengths are passed in.** The old
    `beamhard_coefs` built a water phantom and forward-projected it with
    the old fan projector; `beamhard_coefs2` took a geometry object. Both
    are replaced by one `beamhard_coefs(e_arr, counts, path_lengths, ...)`
    so xcompy does not need vir. Get chord lengths from vir (for example
    the analytic sinogram of a water cylinder) and pass them.
11. **No printing.** `line_ints_energy2sum` printed I0.

## xcompy.py -> xcompy.attenuation

| Old | New | Notes |
|---|---|---|
| `elematten(elem, E, attentype)` | `element_cross_section(z, e_arr, kind="total")` | E in **keV** (was eV); barn/atom |
| `cmpatten(name, E, attentype)` | `mass_atten(material, e_arr, kind="total")` | [cm²/g] |
| `mixatten(mixture, E, attentype)` | `mass_atten(material, e_arr, kind="total")` | one function for formulas, mixtures and names |
| — | `linear_atten(material, e_arr, rho=None)` | new: mass_atten × density [1/cm] |
| `getRho(matname)` | `material_density(name)` | KeyError for an unknown name |
| `getFormula(matname)` | `material_formula(name)` | KeyError for an unknown name |
| — | `material_names()` | new: names in data/materials.csv |
| `getAtomicMass(elem)` | `atomic_mass(z)` | |
| `gridenergies(elem)` | `grid_energies(z)` | **keV** (was eV) |
| `parseElement(symbol)` | `atomic_number(symbol)` | |
| `parseAtmNum(a_num)` | `element_symbol(z)` | |
| — | `parse_formula(formula)` | new: {"H": 2.0, "O": 1.0} |
| `getEnergyTransfer(energies)` | `water_mass_energy_absorption(e_arr)` | log-log interpolation |
| `toshibaatten` (called, never defined) | removed | Toshiba tables moved to the project |

Material strings: `"H2O"`, `"Lu1.8Y0.2SiO5"`, `"H2O(0.95)NaCl(0.05)"`
(mass fractions) or a table name such as `"water"`. The old leading `*` for
names is still accepted and ignored. The argument `attentype` is now
`kind`, with the same values: `"total"`, `"coh"`, `"incoh"`, `"pe"`,
`"ppnuc"`, `"ppelec"`.

## vir.processing.spectrums -> xcompy.spectrum

| Old | New | Notes |
|---|---|---|
| `LoadSpectrum(SpectrumName)` | `load_spectrum(name)` | returns `(e_samp, c_samp)`; reads package data, not a path |
| — | `spectrum_names()` | new: Boone120kV, spec80, spec120, spec140 |
| `Spectrum(spectrum_name, I0)` | `Spectrum.from_name(name, n_photons)` | |
| — | `Spectrum(e_samp, c_samp, n_photons)` | new: from arrays in memory |
| — | `Spectrum.mono(energy, n_photons)` | new: one energy |
| `.sampled_energies` | `.e_samp` | |
| `.sampled_counts` | `.c_samp` | |
| `.uniform_samples` | `.uniform` | |
| `.energies` | `.e_arr` | |
| `.counts` | `.counts` | |
| `.norm_counts` | `.w_arr` | |
| `.total_counts` | `.n_photons` | |
| `.effective_energy()` | `.e_eff()` | |
| `.effective_mu_water()` | `.mass_atten_eff(material="H2O")` | [cm²/g] |
| `.Filter(material, thickness, normalize)` | `.filter(material, thickness, rho=None, normalize=True)` | sum-based; `rho` overrides table |
| `.inter_energies(energies)` | `.resample(e_samp)` | |
| `.delta_energies()`, `.mid_energies()`, `.mid_counts()`, `.sampled_counts_total()` | removed (internal) | |
| `Spectrum_old` | removed | |

## vir.processing.beamhard -> xcompy.beamhard

| Old | New | Notes |
|---|---|---|
| `beamhard_coefs(energies, counts, det_prob, FocalLength, src_det, alpha)` | `beamhard_coefs(e_arr, counts, path_lengths, mu_eff=None, weights=1.0)` | pass the calibration chord lengths; `weights` replaces `det_prob`/`alpha` |
| `beamhard_coefs2(energies, counts, g, atten_eff)` | `beamhard_coefs(...)` | as above |
| `beamhard_cor(line_ints, coefs, mu)` | `beamhard_correct(line_ints, coefs, mu_eff)` | |
| `beamhard_cor_table(line_ints, energies, counts, g, atten_eff)` | `beamhard_table_correct(line_ints, e_arr, counts, mu_eff=None, max_length=80, n_lengths=1000)` | unused `g` dropped |
| — | `water_mu_eff(e_arr, counts)` | new: water at the effective energy [1/cm] |
| `water_tub_phantom(...)` | removed | use vir phantoms or analytic chord lengths |

`weights` is the detector weight per bin: `detector_efficiency(...)` for
photon counting, times `e_arr` for energy integrating (the old
`alpha*energies*det_prob`).

## vir.processing.sino_tools -> xcompy.line_ints

| Old | New | Notes |
|---|---|---|
| `line_ints_mat2energy(line_ints_mats, attenuations)` | `energy_line_ints(lengths, mu)` | any leading dims, not only (na, nu) |
| `line_ints_noiseless(line_ints_energy, spec)` | `mean_line_ints(line_ints_e, spec.w_arr)` | |
| `line_ints_noise(...)` | removed | was a copy of the noiseless function; use `poly_line_ints(..., n_real=...)` |
| `line_ints_energy2sum(line_ints_energy, spec, det_prob, alpha, reals)` | `poly_line_ints(line_ints_e, counts, weights=1.0, n_real=0, rng=None)` | `rng` for repeatable noise; noise axis first |
| `line_ints2tran(line_ints, spec)` | `transmission(line_ints, counts)` | |
| `tran2line_ints(I, I0)` | `line_ints_from_transmission(trans, i0)` | works with scalar i0; zero handling fixed |
| `detector_prob(energies, material, thickness, rho)` | `detector_efficiency(e_arr, material, thickness, rho=None)` | |
| `atten2HU(rec, EffMuWater)` | `mu_to_hu(mu, mu_water)` | |
| `CreateViewsArray(...)`, `CreateColsArray(...)` | removed | use `vir.acq.Scan` (`ang_arr`, `u_arr`, `gamma_arr`) |

## Data files

Package data lives in `xcompy/data/` and is found from the package folder,
so it works on any OS (the old code opened `data/` while the folder was
`Data/`, which failed on Linux).

Kept: `MDATX3.001` to `MDATX3.100` (XCOM element files),
`XCOM_README.txt`, `MDATX3_FORMAT.txt`.

New or replaced:

| Old | New |
|---|---|
| `lookuptable.csv`, `lookuptable.txt`, `densities.dat` | `materials.csv` (name, density_g_cm3, formula) |
| `energy-transfer.csv` | `water_mu_en.csv` (energy_keV, mu_rho_cm2_g, mu_en_rho_cm2_g) |
| vir `Spectrums/` Boone120kV, spec80, spec120, spec140 | `spectra/*.csv` (energy_keV, counts) |

Moved out to project folders: `Toshiba_*.dat` and the Accuray and Diamond
spectra.

Removed: `XCOM.f`, `ATWTS.DAT`, `ENB.DAT`, `HASH1.DAT`, `HASH2.DAT`,
`INDEX.DAT` (Fortran program files not used by Python),
`water_meac.mat`, `water_meac.txt`, `README_FORMATTING.txt~`,
`spyder_crash.log`, `test.py`, `getAtomicMass.py`, `equiangular.svg` and
compiled `.pyc` files.
