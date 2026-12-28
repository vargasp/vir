"""
Compare the updated compare_resolution.py (vir.image.resolution's
real-data functions) with the original script on synthetic volumes with
known widths, shifts and correlated noise.

Usage: python -I compare_resolution_script.py OLD_SCRIPT NEW_SRC NEW_SCRIPT
    OLD_SCRIPT   the original compare_resolution.py
    NEW_SRC      the new src folder
    NEW_SCRIPT   moved_out/helical/compare_resolution.py
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

OLD, SRC, NEW = (Path(p) for p in sys.argv[1:4])
sys.path.insert(0, str(SRC))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


old = load("old_cr", OLD)
new = load("new_cr", NEW)

n_fail = 0
n_check = 0


def check(name, ok, info=""):
    global n_fail, n_check
    n_check += 1
    n_fail += not ok
    print(("ok   " if ok else "FAIL ") + name + (f": {info}" if info else ""))


rng = np.random.default_rng(3)
nx, ny, nz, dz = 90, 84, 60, 0.1
x = np.arange(nx)[:, None, None]
y = np.arange(ny)[None, :, None]
z = np.arange(nz)[None, None, :]*dz
truth = [(2.0, 1.0, (0, 0, 0)), (2.0, 1.0, (0.4, -0.3, 0.2)),
         (2.4, 1.3, (-0.6, 0.5, -0.1)), (2.4, 1.0, (0.2, 0.2, 0.3))]
vols = []                                      # vol[ix, iy, iz]
for sxy, sz, sh in truth:
    v = (np.exp(-((x - 45.3 - sh[0])**2 + (y - 40.2 - sh[1])**2)
                /(2*sxy**2) - (z - 3.0 - sh[2])**2/(2*sz**2)) + 0.3)
    n = gaussian_filter(rng.normal(size=v.shape), (1.0, 1.0, 3.0))
    vols.append(v + n*0.03/n.std())
names = ["a", "a2", "blur", "blurxy"]

old_rows = old.analyse(np.array([v.transpose(2, 1, 0) for v in vols]),
                       names, dz)
new_rows = [new.analyse_volume(v, nm, dz) for v, nm in zip(vols, names)]

for o, r in zip(old_rows, new_rows):
    nm = r["name"]
    check(f"{nm}: feature found at the same place",
          (o["cx"], o["cy"]) == (r["cx"], r["cy"]))
    for key in ("sigma_xy", "sigma_z", "amp", "bg", "z0", "x0", "y0"):
        check(f"{nm}: {key} identical", np.isclose(o[key], r[key],
                                                    atol=1e-6),
              f"{o[key]:.6f} vs {r[key]:.6f}")
    check(f"{nm}: noise identical", np.isclose(o["noise"], r["noise"]))
    # errors differ only through the noise block (kept clear of the
    # feature) and the y half-width in the noise cell
    for key in ("xy", "z"):
        ratio = r[f"err_sigma_{key}"]/o[f"err_{key}"]
        check(f"{nm}: err_{key} within 15% of the original", abs(ratio - 1)
              < 0.15, f"ratio {ratio:.3f}")

for r, (sxy, sz, sh) in zip(new_rows, truth):
    check(f"{r['name']}: sigma_xy within 3 errors of truth {sxy}",
          abs(r["sigma_xy"] - sxy) < 3*r["err_sigma_xy"])

diffs = new.pairs(new_rows)
d = {(p["b"], p["a"], p["axis"]): p for p in diffs}
p = d["blur", "a", "xy"]
check("blur - a in xy: within 2 errors of 2.4^2 - 2^2 = 1.76",
      abs(p["d_sigma2"] - 1.76) < 2*p["err"],
      f"{p['d_sigma2']:.3f} +- {p['err']:.3f}")
p = d["blurxy", "a", "z"]
check("blurxy - a in z: no extra blur (not significant)",
      not p["significant"], f"{p['d_sigma2']:.3f} +- {p['err']:.3f}")

print(f"{n_check} checks, {n_fail} failed")
sys.exit(n_fail > 0)
