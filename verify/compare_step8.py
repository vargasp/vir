"""
Step 8 checks: every file of the original vir is accounted for, and the
deleted processing/geom.py is covered by vir.analytic_geom.

Usage: python -I compare_step8.py ORIG_VIR RESET_ROOT
    ORIG_VIR     the original vir folder
    RESET_ROOT   the reset folder (holding src, scripts, moved_out, docs)
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np

ORIG, ROOT = (Path(p) for p in sys.argv[1:3])
sys.path.insert(0, str(ROOT/"src"))

import vir  # noqa: E402

n_fail = 0
n_check = 0


def check(name, ok, info=""):
    global n_fail, n_check
    n_check += 1
    n_fail += not ok
    print(("ok   " if ok else "FAIL ") + name + (": " + info if info else ""))


# Where each original file went. A destination is a path under ROOT, or
# "deleted". Several original files merged into one new module.
S, D = "src/vir/", "src/vir/deprecated/"
DEST = {
    "__init__.py": S + "__init__.py",
    "affine_transforms.py": S + "affine.py",
    "analytic_geom.py": S + "analytic_geom.py",
    "blur.py": "deleted",
    "comp_vision.py": S + "affine.py",  # not in the uploaded vir folder
    "core/__init__.py": S + "__init__.py",
    "core/core_funcs.py": S + "core.py",
    "deprecated/__init__.py": D + "__init__.py",
    "deprecated/proj.py": D + "proj.py",
    "deprecated/proj_ctype.py": D + "proj_ctype.py",
    "deprecated/proj_cuda.py": D + "proj_cuda.py",
    "deprecated/proj_mp.py": D + "proj_mp.py",
    "deprecated/proj_numba.py": D + "proj_numba.py",
    "deprecated/projection_c (vargasp@uchicago.edu).c": "deleted",
    "deprecated/projection_c.c": D + "projection_c.c",
    "dering.py": S + "image/dering.py",
    "dering/0031-9155_54_12_018.pdf": "docs/0031-9155_54_12_018.pdf",
    "filtration.py": S + "recon/filtration.py",
    "fwhm.py": S + "image/resolution.py",
    "images.py": "src/vt/ticks.py",
    "intersection_sino.py": S + "proj/analytic_sino.py",
    "iter/siddons.c": D + "siddons.c",
    "iter/siddons.h": D + "siddons.h",
    "iter/sirt_dd.py": S + "recon/sirt.py",
    "iter/sirt_numba.py": S + "recon/sirt.py",
    "mpct.py": D + "mpct.py",
    "phantoms.py": S + "phantoms.py",
    "processing/Example_Scripts/spectrums_examples.py":
        "scripts/examples/xcompy_spectrum.py",
    "processing/P1_p8.pdf": "deleted",
    "processing/P2_p8.pdf": "deleted",
    "processing/P3_p8.pdf": "deleted",
    "processing/SIRT/sirt.py": "moved_out/pyramid/sirt.py",
    "processing/SIRT/sirt_test_lets.py": "moved_out/pyramid/sirt_test_lets.py",
    "processing/beamhard.py": "src/xcompy/beamhard.py",
    "processing/filt2.py": "deleted",
    "processing/geom.py": "deleted",
    "processing/image_analysis.py": S + "image/resolution.py",
    "processing/plot_helical_sampling.py":
        "project: derenzo scripts/helical_sampling_figure.py",
    "processing/proj2.py": D + "proj2.py",
    "processing/reconstruction.py": S + "recon/fbp.py",
    "processing/rot_img.py": "moved_out/archive/rot_img.py",
    "processing/sino_tools.py": "src/xcompy/line_ints.py",
    "processing/spectrums.py": "src/xcompy/spectrum.py",
    "processing/sphere_test.py": "moved_out/archive/sphere_test.py",
    "processing/transformation.py": S + "image/polar.py",
    "processing/vir_vert.py": "deleted",
    "proj/__init__.py": S + "proj/__init__.py",
    "proj/analytic_sino.py": S + "proj/analytic_sino.py",
    "proj/dd.py": S + "proj/dd.py",
    "proj/pd.py": S + "proj/pd.py",
    "proj/pf.py": S + "proj/pf.py",
    "proj/rd.py": S + "proj/rd.py",
    "proj1.py": D + "proj1.py",
    "proj_geom.py": S + "acq.py",
    "psf.py": S + "image/psf.py",
    "rot_cal.py": S + "sino/rotation.py",
    "sino_calibration.py": S + "sino/calibration.py",
    "sinogram.py": S + "sino/rotation.py",
    "test_vos.py": "tests/vos/test_paths.py",
    "trajectory.py": S + "sino/helical.py",
    "tv.py": "moved_out/archive/tv.py",
}

orig_files = sorted(p.relative_to(ORIG).as_posix() for p in ORIG.rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts)
missing = [f for f in orig_files if f not in DEST]
check("every original file has a destination", not missing, str(missing))
# "project: NAME PATH" marks a file that left the repository for a project
bad = [f"{f} -> {d}" for f, d in DEST.items()
       if d != "deleted" and not d.startswith("project:")
       and not (ROOT/d).is_file()]
check("every destination exists", not bad, str(bad))
gone = [f for f, d in DEST.items() if d == "deleted"]
print("     deleted:", ", ".join(gone))
left = [f"{f} -> {d[9:]}" for f, d in DEST.items()
        if d.startswith("project:")]
print("     in projects:", ", ".join(left))

# vir must not import the archive
for m in vir._MODULES:
    getattr(vir, m)
check("import vir and its modules leaves vir.deprecated unloaded",
      "vir.deprecated" not in sys.modules)
import vir.deprecated  # noqa: E402,F401
check("vir.deprecated imports with no output and no side imports",
      not any(m.startswith("vir.deprecated.") for m in sys.modules))

# processing/geom.py against vir.analytic_geom
spec = importlib.util.spec_from_file_location("old_geom",
                                              ORIG/"processing/geom.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
ag = vir.analytic_geom
rng = np.random.default_rng(8)
err_pt = err_dist = 0.0
for _ in range(200):
    p0, p1, p2, q0, q1 = rng.normal(size=(5, 3))
    pt_old = old.line_plane_int(old.line2pts_parm(q0, q1),
                                old.plane3pts_std(p0, p1, p2))
    pt_new = ag.line_plane_inter(ag.line_from_points(q0, q1),
                                 ag.plane_from_points(p0, p1, p2))
    err_pt = max(err_pt, np.abs(pt_old - pt_new).max()
                 / max(1.0, np.abs(pt_old).max()))
    # the point lies on both planes' zero sets
    pl = ag.plane_from_points(p0, p1, p2)
    err_dist = max(err_dist, abs(ag.point_plane_dist(pt_new, pl)))
check("geom line-plane intersection = analytic_geom", err_pt < 1e-9,
      f"max rel diff {err_pt:.1e}")
check("intersection lies on the plane", err_dist < 1e-8,
      f"max dist {err_dist:.1e}")

print(f"{n_check} checks, {n_fail} failed")
sys.exit(n_fail > 0)
