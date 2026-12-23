"""Compare the step-7 xcompy rewrite with the originals (not shipped)."""
import importlib.util
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

XC_ORIG, VIR_ORIG, SPEC_DIR, NEW = (Path(p) for p in sys.argv[1:5])
warnings.simplefilter("ignore")

# Original xcompy (its data folder renamed to lowercase so it runs on Linux)
sys.path.insert(0, str(XC_ORIG.parent))
import xcompy as oxc  # noqa: E402
sys.path.pop(0)
del sys.modules["xcompy"]
for k in [k for k in sys.modules if k.startswith("xcompy.")]:
    del sys.modules[k]

# Original spectrums.py, with its Data/Spectrums folder beside it
tmp = Path(tempfile.mkdtemp())
shutil.copy(VIR_ORIG/"processing"/"spectrums.py", tmp)
(tmp/"Data").mkdir()
shutil.copytree(SPEC_DIR, tmp/"Data"/"Spectrums")
# an unevenly sampled spectrum (the old loader skips its first 3 rows)
E_UN = np.array([0, 0, 0, 10., 12., 15., 20., 28., 40., 55., 70., 90., 120.])
C_UN = np.array([0, 0, 0, 0., 5., 30., 80., 120., 90., 50., 20., 5., 0.])
np.savetxt(tmp/"Data"/"Spectrums"/"uneven.csv", np.c_[E_UN, C_UN],
           delimiter=",")
sys.modules["xcompy"] = oxc


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


np.trapz = np.trapezoid                       # removed in NumPy 2.x
ospec = load("ospec", tmp/"spectrums.py")
osino = load("osino", VIR_ORIG/"processing"/"sino_tools.py")
src = (VIR_ORIG/"processing"/"beamhard.py").read_text()
ns = {"np": np, "xc": oxc}
exec(src.split("def beamhard_coefs2")[0].split("from scipy import "
                                               "interpolate")[1], ns := {
    **ns, "interpolate": __import__("scipy.interpolate",
                                    fromlist=["x"])})
del sys.modules["xcompy"]

sys.path.insert(0, str(NEW))
import xcompy as xc  # noqa: E402

res = {}


def close(a, b, rtol=1e-10, atol=0.0):
    return np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=rtol,
                       atol=atol, equal_nan=True)


# ---- elements: same algorithm, keV in place of eV
e_kev = np.concatenate([np.logspace(0.01, 4.9, 400), [1022.5, 3000., 1.5e4]])
for z in (1, 6, 8, 20, 26, 53, 64, 74, 82, 92):
    for kind in ("total", "pe", "coh", "incoh"):
        res[f"element_cross_section z={z} {kind}"] = close(
            xc.element_cross_section(z, e_kev, kind),
            oxc.elematten(z, e_kev*1e3, kind))
    res[f"atomic_mass z={z}"] = xc.atomic_mass(z) == oxc.getAtomicMass(z)
    res[f"grid_energies z={z}"] = close(xc.grid_energies(z)*1e3,
                                        oxc.gridenergies(z), rtol=0) or \
        close(xc.grid_energies(z)*1e3, oxc.elematten(z)*0 +
              oxc.gridenergies(z), atol=1.0)
    res[f"symbols z={z}"] = (xc.element_symbol(z) == oxc.parseAtmNum(z) and
                             xc.atomic_number(oxc.parseAtmNum(z)) == z)

e_pp = np.logspace(np.log10(1100), 5, 200)
o_pp = oxc.elematten(82, e_pp*1e3, "ppelec")
n_pp = xc.element_cross_section(82, e_pp, "ppelec")
print(f"  Pb ppelec just above 2.044 MeV: old {o_pp[e_pp > 2100][0]:.3g}, "
      f"new {n_pp[e_pp > 2100][0]:.3g} barn (old formula was inverted); "
      "'total' never used these and is unchanged")

# ---- compounds, mixtures, materials (Avogadro 6.022e23 -> 6.02214076e23)
e = np.linspace(10, 150, 57)
for mat in ("H2O", "Gd2O2S", "Ca5P3O13H", "NH4MgPO4H12O6", "H2O(95)Na(5)",
            "*air", "*borosilicate", "*lexan", "*bone", "*W"):
    res[f"mass_atten {mat}"] = close(xc.mass_atten(mat, e),
                                     oxc.mixatten(mat, e), rtol=4e-5)
res["mass_atten 'water' by name (old: 0)"] = close(
    xc.mass_atten("water", e), oxc.mixatten("H2O", e), rtol=4e-5)
for name in ("air", "bone", "Gd", "LYSO", "water"):
    res[f"material_density {name}"] = \
        xc.material_density(name) == oxc.getRho(name)
    res[f"material_formula {name}"] = \
        xc.material_formula(name) == oxc.getFormula(name)
lyso_new = xc.mass_atten("*LYSO", 60.0)[0]
lyso_true = (1.8*xc.mass_atten("Lu", 60.)*xc.atomic_mass(71)
             + .2*xc.mass_atten("Y", 60.)*xc.atomic_mass(39)
             + xc.mass_atten("Si", 60.)*xc.atomic_mass(14)
             + 5*xc.mass_atten("O", 60.)*xc.atomic_mass(8))[0] / (
    1.8*xc.atomic_mass(71) + .2*xc.atomic_mass(39) + xc.atomic_mass(14)
    + 5*xc.atomic_mass(8))
res["LYSO fractional counts now correct"] = close(lyso_new, lyso_true)
print(f"  LYSO at 60 keV: old {oxc.mixatten('*LYSO', [60.])[0]:.4f}, "
      f"new {lyso_new:.4f} cm^2/g")

# ---- water energy absorption: equal on the table, log-log between
grid = np.loadtxt(NEW/"xcompy"/"data"/"water_mu_en.csv", delimiter=",",
                  skiprows=1)[:, 0]
res["water_mass_energy_absorption on table"] = close(
    xc.water_mass_energy_absorption(grid), oxc.getEnergyTransfer(grid),
    rtol=1e-5)
mid = np.sqrt(grid[1:]*grid[:-1])
d = xc.water_mass_energy_absorption(mid)/oxc.getEnergyTransfer(mid) - 1
print(f"  water mu_en/rho between table points: log-log vs linear differ "
      f"by up to {100*np.max(np.abs(d)):.0f}%")

# ---- spectra
for name in ("Boone120kV", "uneven"):
    o = ospec.Spectrum(name)
    if name == "uneven":
        e_s, c_s = E_UN[3:], C_UN[3:]
    else:
        e_s, c_s = xc.load_spectrum(name)
    n = xc.Spectrum(e_s, c_s)
    res[f"Spectrum {name} bins"] = close(n.e_arr, o.energies) and \
        close(n.counts, o.counts) and close(n.w_arr, o.norm_counts)
    res[f"Spectrum {name} e_eff, mu_eff"] = close(
        n.e_eff(), o.effective_energy()) and close(
        n.mass_atten_eff(), o.effective_mu_water(), rtol=4e-5)
    o2 = ospec.Spectrum(name, I0=1e6)
    n2 = xc.Spectrum(e_s, c_s, n_photons=1e6)
    res[f"Spectrum {name} n_photons"] = close(n2.counts, o2.counts)
    new_e = np.linspace(20, 110, 37)
    o2.inter_energies(new_e)
    n2.resample(new_e)
    res[f"Spectrum {name} resample"] = close(n2.counts, o2.counts)
for name in ("spec80", "spec120", "spec140"):
    o = ospec.Spectrum(name)
    n = xc.Spectrum(*xc.load_spectrum(name))
    print(f"  {name}: e_eff old {o.effective_energy():.3f} keV (binned "
          f"between samples, 3 rows dropped), new {n.e_eff():.3f} keV")
m = xc.Spectrum.mono(70.0)
om = ospec.Spectrum("Mono70")
res["Spectrum.mono"] = close(m.counts, om.counts) and m.e_eff() == 70.0
f = xc.Spectrum(*xc.load_spectrum("Boone120kV"))
f.filter("Al", 0.3)
res["filter keeps n_photons (old trapz did not)"] = close(f.counts.sum(),
                                                         f.n_photons)

# ---- beam hardening and line integrals (same formulas)
spec = xc.Spectrum(*xc.load_spectrum("Boone120kV"))
mu_eff = xc.water_mu_eff(spec.e_arr, spec.counts)
li = np.linspace(0, 6, 50)
res["beamhard_table_correct == beamhard_cor_table"] = close(
    xc.beamhard_table_correct(li, spec.e_arr, spec.counts, mu_eff),
    ns["beamhard_cor_table"](li, spec.e_arr, spec.counts, None, mu_eff),
    rtol=1e-4)
coefs = np.array([0.01, 1.02, -0.003])
res["beamhard_correct == beamhard_cor"] = close(
    xc.beamhard_correct(li, coefs, mu_eff), ns["beamhard_cor"](li, coefs,
                                                                mu_eff))
L = np.random.default_rng(0).random((5, 7, 2))
mu2 = np.vstack([xc.linear_atten("water", spec.e_arr),
                 xc.linear_atten("bone", spec.e_arr)])
res["energy_line_ints (materials)"] = close(xc.energy_line_ints(L, mu2),
                                            osino.line_ints_mat2energy(L, mu2))
res["energy_line_ints (one material)"] = close(
    xc.energy_line_ints(L[..., 0], mu2[0]),
    osino.line_ints_mat2energy(L[..., 0], mu2[0]))
lie = xc.energy_line_ints(L, mu2)


class S:
    energies, counts = spec.e_arr, spec.counts


res["transmission"] = close(xc.transmission(lie, spec.counts),
                            osino.line_ints2tran(lie, S))
i = np.array([[50., 20.], [7., 1.]])
res["line_ints_from_transmission"] = close(
    xc.line_ints_from_transmission(i, 100.),
    osino.tran2line_ints(i, np.full(i.shape, 100.)))
res["mu_to_hu"] = close(xc.mu_to_hu(li, 0.2), osino.atten2HU(li, 0.2))
res["detector_efficiency"] = close(
    xc.detector_efficiency(e, "GOS", 0.05),
    osino.detector_prob(e, "*GOS", 0.05, oxc.getRho("GOS")), rtol=4e-5)
old = osino.line_ints_energy2sum(lie, S, det_prob=1.0, alpha=0)
new = xc.poly_line_ints(lie, spec.counts)
print(f"  poly_line_ints (sum) vs old (trapz): max diff "
      f"{np.max(np.abs(new - old)):.1e}")
res["poly_line_ints ~ line_ints_energy2sum"] = close(new, old, rtol=1e-3)

bad = [k for k, v in res.items() if not v]
print(f"{len(res)} checks, {len(bad)} failed")
for k in bad:
    print("  FAIL", k)
