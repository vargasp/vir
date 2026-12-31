"""
Compare plot_imp_resolution.py (in the helical project, a call of
vlab.resolution.compare_resolution) with the version it replaces, on
synthetic volumes: fitted rows, pair differences and every data point and
curve of the four graphs. The new JSON keeps the noise correlation
half-widths as one list, acf_halfwidth, where the old one had acf_x_px,
acf_y_px and acf_z_rows; they are compared as such.

    python verify/compare_imp_resolution.py <old plot_imp_resolution.py> \\
        <src> <new plot_imp_resolution.py>

Prints one line per check and exits with status 1 if any fails.
"""

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

OLD, SRC, NEW = (Path(p).resolve() for p in sys.argv[1:4])
sys.path.insert(0, str(SRC))

import matplotlib                                         # noqa: E402
matplotlib.use("Agg")
import vt                                                 # noqa: E402
import vt.resolution                                      # noqa: E402


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


captured = {}


def capture(fig, path=None, dpi=None):
    """Stand-in for vt.show_or_save: keep every line's data."""
    ax = fig.axes[0]
    lines = [ln.get_xydata() for ln in ax.lines]
    bars = [c.get_segments() for c in ax.collections
            if hasattr(c, "get_segments")]
    captured[Path(path).name] = (lines, bars,
                                 [t.get_text() for t in ax.get_xticklabels()])
    matplotlib.pyplot.close(fig)


vt.show_or_save = capture
vt.resolution.show_or_save = capture


def old_layout(row):
    """New fit row in the old JSON layout (acf_halfwidth split)."""
    row = dict(row)
    hw = row.pop("acf_halfwidth")
    row.update(acf_x_px=hw[0], acf_y_px=hw[1], acf_z_rows=hw[2])
    return row
old = load(OLD, "old_imp")
new = load(NEW, "new_imp")


def volumes(seed=3):
    """(n, z, y, x) volumes of one blurred particle, shifted, plus noise."""
    rng = np.random.default_rng(seed)
    nz, ny, nx = 60, 48, 50
    z, y, x = np.meshgrid(np.arange(nz)*0.5, np.arange(ny), np.arange(nx),
                          indexing="ij")
    out = []
    for k, (sxy, sz, sh) in enumerate(((1.6, 2.0, 0.0), (1.9, 2.0, 0.6),
                                       (1.6, 2.6, -0.4))):
        g = np.exp(-((x - 25.3 - sh)**2 + (y - 23.8)**2)/(2*sxy**2)
                   - (z - 14.6 - sh)**2/(2*sz**2))
        out.append(100 + 40*g + rng.normal(0, 1.0, g.shape))
    return np.array(out)


n_check = n_fail = 0


def check(name, ok):
    global n_check, n_fail
    n_check += 1
    n_fail += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}")


def same(a, b, tol=1e-9):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, str) or isinstance(a, bool) or a is None:
        return a == b
    return bool(np.allclose(np.asarray(a, float), np.asarray(b, float),
                            rtol=tol, atol=tol, equal_nan=True))


arr = volumes()
names = ["p1", "p1_conj", "p2"]
for model in ("xy_z", "ortho"):
    for centre in (None, (25, 24)):
        with tempfile.TemporaryDirectory() as t_old, \
                tempfile.TemporaryDirectory() as t_new:
            captured.clear()
            old.plot_imp_resolutions(arr, dz=0.5, centre=centre,
                                     out=Path(t_old), model=model,
                                     names=names)
            got_old = dict(captured)
            captured.clear()
            new.plot_imp_resolutions(arr, dz=0.5, centre=centre,
                                     out=Path(t_new), model=model,
                                     names=names)
            got_new = dict(captured)
            j_old = json.loads((Path(t_old)/"resolution_compare.json")
                               .read_text())
            j_new = json.loads((Path(t_new)/"resolution_compare.json")
                               .read_text())
        tag = f"{model}, centre={centre}"
        check(f"{tag}: json volumes",
              same(j_old["volumes"], [old_layout(r) for r in j_new["volumes"]]))
        check(f"{tag}: json pairs", same(j_old["pairs"], j_new["pairs"]))
        for name in sorted(got_old):
            check(f"{tag}: {name} lines, error bars, labels",
                  name in got_new and same(got_old[name], got_new[name]))
        check(f"{tag}: same graph files", got_old.keys() == got_new.keys())

with tempfile.TemporaryDirectory() as t:
    p = Path(t)/"imp.npy"
    np.save(p, arr)
    captured.clear()
    new.main([str(p), "--names", *names, "--dz", "0.5", "--skip", "p2",
              "--out", str(Path(t)/"o")])
    j = json.loads((Path(t)/"o"/"resolution_compare.json").read_text())
    check("command line: --skip leaves out a volume",
          [v["name"] for v in j["volumes"]] == ["p1", "p1_conj"])

print(f"{n_check} checks, {n_fail} failed")
sys.exit(1 if n_fail else 0)
