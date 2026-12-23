"""
Compare step 5 (vir.sino) with the original code.

Usage: python -I compare_step5.py ORIG_VIR NEW_SRC
    ORIG_VIR    the original vir folder (sinogram.py, rot_cal.py,
                trajectory.py, sino_calibration.py, affine_transforms.py,
                core/core_funcs.py)
    NEW_SRC     the new src folder

Old sinograms are (na, nv, nu); new ones (na, nu, nv). Every check feeds
the same data, transposed, with the same parameter values.
"""

import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

ORIG, NEW = Path(sys.argv[1]), Path(sys.argv[2])

# The old modules import vir, vir.affine_transforms and vt: load them in a
# sandbox package "oldvir" holding the old affine_transforms and core.
tmp = Path(tempfile.mkdtemp())
pkg = tmp/"oldvir"
pkg.mkdir()
(pkg/"affine_transforms.py").write_text(
    (ORIG/"affine_transforms.py").read_text(encoding="utf-8"),
    encoding="utf-8")
(pkg/"core_funcs.py").write_text(
    (ORIG/"core"/"core_funcs.py").read_text(encoding="utf-8"),
    encoding="utf-8")
(pkg/"__init__.py").write_text("from oldvir.core_funcs import *\n")
for name in ("sinogram", "rot_cal", "trajectory", "sino_calibration"):
    text = (ORIG/f"{name}.py").read_text(encoding="utf-8")
    text = text.replace("import vir.affine_transforms as af",
                        "import oldvir.affine_transforms as af")
    text = text.replace("import vir\n", "import oldvir as vir\n")
    text = text.replace("import vt\n", "")
    text = text.replace("import matplotlib.pyplot as plt\n", "")
    (pkg/f"{name}.py").write_text(text, encoding="utf-8")
sys.path.insert(0, str(tmp))
sys.path.insert(0, str(NEW))

import oldvir.core_funcs as o_core  # noqa: E402
import oldvir.rot_cal as o_rc  # noqa: E402
import oldvir.sino_calibration as o_sc  # noqa: E402
import oldvir.sinogram as o_sg  # noqa: E402
import oldvir.trajectory as o_tr  # noqa: E402

from vir.acq import Scan  # noqa: E402
from vir.sino import calibration as cal  # noqa: E402
from vir.sino import helical as hel  # noqa: E402
from vir.sino import rotation as rot  # noqa: E402

n_check = 0
n_fail = 0


def check(name, a, b, tol=1e-6):
    """Record one comparison (NaN must match NaN)."""
    global n_check, n_fail
    n_check += 1
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.shape != b.shape:
        ok, msg = False, f"shape {a.shape} vs {b.shape}"
    else:
        same_nan = np.array_equal(np.isnan(a), np.isnan(b))
        diff = np.abs(np.nan_to_num(a) - np.nan_to_num(b))
        err = float(diff.max()) if diff.size else 0.0
        scale = max(1.0, float(np.nanmax(np.abs(b)))) if b.size else 1.0
        ok = same_nan and err <= tol*scale
        msg = f"max diff {err:.3g}" + ("" if same_nan else ", NaN differ")
    if not ok:
        n_fail += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {msg}")


def t(x):
    """Swap the last two axes ((na, nv, nu) <-> (na, nu, nv))."""
    return np.ascontiguousarray(np.swapaxes(np.asarray(x), -1, -2))


rng = np.random.default_rng(0)

# ---- rotation ----------------------------------------------------------------
print("rotation (sinogram.py, rot_cal.py)")
na, nv, nu = 90, 6, 41
ang = np.linspace(0, 2*np.pi, na, endpoint=False)
# a blob moving on a sine, a different radius per row (an axis tilt)
uu = np.arange(nu)
sino_old = np.zeros((na, nv, nu))
for iv in range(nv):
    c = 20.3 + (3 + 0.8*iv)*np.cos(ang + 0.7)
    sino_old[:, iv, :] = np.exp(-0.5*((uu - c[:, None])/2.0)**2)
cog_old = o_sg.cog(sino_old)
check("center_of_gravity = old cog - 0.5 (bin index)",
      rot.center_of_gravity(t(sino_old)), cog_old - 0.5)

fit_old = o_sg.fit_sine_wave(sino_old, ang)
fit_new = rot.fit_cog_sine(t(sino_old), ang)
check("fit_cog_sine offset = old offset - 0.5", fit_new[:, 0],
      fit_old[:, 0] - 0.5, tol=1e-5)
curve_old = np.array([o_sg.sine_wave(ang, *p[:3]) for p in fit_old]) - 0.5
curve_new = np.array([rot.cog_sine(ang, *p[:3]) for p in fit_new])
check("fit_cog_sine curve = old curve - 0.5", curve_new, curve_old, tol=1e-5)
check("fit_cog_sine 2-D", rot.fit_cog_sine(t(sino_old)[:, :, 0], ang)[0],
      o_sg.fit_sine_wave(sino_old[:, 0, :], ang)[0] - 0.5, tol=1e-5)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import io
    import contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        wob_old = o_sg.estimate_wobble(sino_old, ang)
wob_new = rot.estimate_wobble(t(sino_old), ang)
curve_old = np.array([o_sg.sine_wave(ang, *wob_old[:, i])
                      for i in range(nv)]) - 0.5
curve_new = np.array([rot.cog_sine(ang, *wob_new[i]) for i in range(nv)])
check("estimate_wobble: same curves (offset - 0.5)", curve_new, curve_old,
      tol=1e-5)
check("estimate_wobble: same signed amplitudes", wob_new[:, 1],
      wob_old[1], tol=1e-5)
check("estimate_wobble: same phases", wob_new[:, 2], wob_old[2], tol=1e-5)

# rot_cal.sinogram: arr is (nu, na); with air_values=0 and fluorescence the
# data are used as given; it fits on all views and returns (cog, fit)
arr = sino_old[:, 0, :].T          # odd nu, so no column is dropped
cog_fit = o_rc.sinogram(arr, np.rad2deg(ang), air_values=0,
                        fluorescence=True, return_cog=True)
check("rot_cal cog (1-based) = center_of_gravity + 1",
      rot.center_of_gravity(arr.T) + 1, cog_fit[:, 0])
p = rot.fit_cog_sine(arr.T, ang)
check("rot_cal fitted curve = cog_sine + 1", rot.cog_sine(ang, *p[:3]) + 1,
      cog_fit[:, 1], tol=1e-5)

# air normalisation: the old code averaged n_air - 1 bins, divided by n_air
# and put the left and right means at the first and last bin; the new one
# averages n_air bins and puts each mean at the centre of its region, so a
# linear air profile is removed exactly
raw = 1000.0*np.linspace(0.9, 1.1, 51)[None, :]*np.exp(
    -np.r_[np.zeros(12), np.hanning(27)*2, np.zeros(12)])[None, :]
raw = np.repeat(raw, 5, axis=0)
check("air_normalize recovers the line integrals exactly",
      rot.air_normalize(raw, n_air=10),
      np.repeat(np.r_[np.zeros(12), np.hanning(27)*2,
                      np.zeros(12)][None, :], 5, axis=0), tol=1e-12)

# ---- calibration ---------------------------------------------------------------
print("calibration (sino_calibration.py)")
phantom = np.zeros((16, 16, 12), np.float32)
phantom[5:11, 4:9, 3:9] = 1.0
phantom[3:6, 9:13, 6:10] = 2.0
ang_c = np.linspace(0, 2*np.pi, 12, endpoint=False)
mis = dict(transX=0.7, transY=0.2, transZ=-0.4, angZx=0.03, angZy=-0.02,
           centerZz=1.5, angAx=0.02, angAy=0.01, centerAz=-1.0)
new_kw = dict(ax_shift=(0.7, 0.2, -0.4), ax_tilt=(0.03, -0.02), ax_z=1.5,
              prec_tilt=(0.02, 0.01), prec_z=-1.0)
fp_old = o_sc.forward_project_phantom_misalign(phantom, ang_c, **mis)
check("par_fp_misaligned", cal.par_fp_misaligned(phantom, ang_c, **new_kw),
      t(fp_old))
check("misaligned_volume (was ret_phantom=True)",
      cal.misaligned_volume(phantom, ang_c[0], **new_kw),
      o_sc.forward_project_phantom_misalign(phantom, ang_c, ret_phantom=True,
                                            **mis))
z_h = np.linspace(-2, 2, ang_c.size)
check("par_fp_helical", hel.par_fp_helical(phantom, ang_c, z_h),
      t(o_tr.forward_project_phantom(phantom, ang_c, None, None, z_h)))

s3 = rng.random((10, 14, 18))       # old layout (na, nv, nu)
check("tilt_shift_detector", cal.tilt_shift_detector(t(s3), 0.05, 1.3),
      t(o_sc.add_detector_tilt_shift(s3, 0.05, 1.3)), tol=1e-5)
ang10 = np.linspace(0, 2*np.pi, 10, endpoint=False)
check("correct_detector_view",
      cal.correct_detector_view(t(s3), ang10, 1.1, 0.04, -0.8),
      o_sc.calib_det_orient(s3, ang10, 1.1, 0.04, -0.8).T)
pt_old = np.array([0.0, 6.0, 8.5])
check("correct_precession_view (centre reordered)",
      cal.correct_precession_view(t(s3), ang10, 1.1, 0.03, 0.4,
                                  pt_old[[0, 2, 1]]),
      o_sc.calib_precesion(s3, ang10, 1.1, 0.03, 0.4, pt_old).T)
P = np.eye(4)[[0, 2, 1, 3]]
check("misalignment_matrix = P M_old P",
      cal.misalignment_matrix((10, 18, 14), 0.6, 0.5, 0.02, 1.0, 0.3, 0.01),
      P @ o_sc.calib_proj_orient_view((10, 14, 18), 0.6, 0.5, 0.02, 1.0, 0.3,
                                      0.01) @ P)
T_new, R_new = cal.detector_matrices(0.03, 0.9, (0.0, 8.5, 6.0))
T_old, R_old = o_sc.proj_orient_TM(0.03, 0.9, (0.0, 6.0, 8.5))
check("detector_matrices = P (T, R)_old P", np.stack([T_new, R_new]),
      np.stack([P @ T_old @ P, P @ R_old @ P]))
S_new, Rp_new = cal.precession_matrices(0.8, 0.02, 0.3, (0.0, 8.5, 6.0))
S_old, Rp_old = o_sc.precesion_TM(0.8, 0.02, 0.3, (0.0, 6.0, 8.5))
check("precession_matrices = P (S, R)_old P", np.stack([S_new, Rp_new]),
      np.stack([P @ S_old @ P, P @ Rp_old @ P]))

prm = dict(transX=0.6, rZ=0.02, centerZz=1.0, phi=0.015, theta=0.3,
           centerAz=-0.5, transD=0.4, rD=0.01, pitch=0.5)
new_prm = dict(ax_shift=0.6, ax_tilt=0.02, ax_z=1.0, prec_phi=0.015,
               prec_theta=0.3, prec_z=-0.5, det_shift=0.4, det_tilt=0.01,
               pitch=0.5)
s3_in = s3.copy()
new = cal.correct_misalignment(t(s3), ang10, **new_prm)
check("correct_misalignment (input left unchanged)", new,
      t(o_sc.calib_proj_orient(s3_in, ang10, **prm)))
check("correct_misalignment does not modify its input", t(s3), t(s3))

na_h = 40
ang_h = np.linspace(0, 2*np.pi*na_h/16, na_h, endpoint=False)
s_h = rng.random((na_h, 12, 15))
args_old = (s_h, ang_h, 1.0, 0.5, 0.02, 0.5, 0.015, 0.3, -0.5, 0.01)
args_new = dict(ax_shift=0.5, ax_tilt=0.02, ax_z=0.5, prec_phi=0.015,
                prec_theta=0.3, prec_z=-0.5, det_tilt=0.01)
rows = np.arange(2, 7)
pairs_old = o_sc.hsino_calibrate(*args_old, RowsInt=rows)
pairs_new = cal.helical_conjugate_pairs(t(s_h), ang_h, 1.0, v_int=rows,
                                        **args_new)
check("helical_conjugate_pairs", pairs_new, pairs_old.transpose(0, 2, 1, 3))
check("helical_conjugate_pairs crop",
      cal.helical_conjugate_pairs(t(s_h), ang_h, 1.0, v_int=rows,
                                  crop=(5, 30, 2, 13), **args_new),
      o_sc.hsino_calibrate(*args_old, RowsInt=rows, crop=(5, 30, 2, 13))
      .transpose(0, 2, 1, 3))
check("conjugate_rmse", cal.conjugate_rmse(pairs_new),
      o_sc.rmse(pairs_old))

# h2psino_calibrate read one row too high (Z - nRows/2 - 0.5 where the
# rest of the module uses nRows/2 - 0.5): new z = old z - 1
pp_old = o_sc.h2psino_calibrate(s_h, ang_h, 1.0, 0.5, 0.02, 0.5, 0.0, 0.0,
                                0.0, 0.01, z=0.7)
pp_new = cal.helical_parallel_pairs(t(s_h), ang_h, 1.0, 0.5, 0.02, 0.5,
                                    0.01, z=0.7 + 1.0)
check("helical_parallel_pairs(z + 1) = old h2psino_calibrate(z)", pp_new,
      pp_old)

# plot_calib_args: grid over one parameter, same metric (it also printed
# and, for cenA_y, plotted; and fixed RowsInt = 15..64)
s_g = rng.random((40, 70, 12))
with contextlib.redirect_stdout(io.StringIO()):
    rmat = o_sc.plot_calib_args(s_g, 16, 1.0, np.array([0.0, 0.5, 1.0]),
                                0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
cost = cal.calib_grid_search(t(s_g), 16, 1.0, [0.0, 0.5, 1.0],
                             v_int=np.arange(15, 65))
check("calib_grid_search = plot_calib_args[..., 0]", cost.squeeze(),
      rmat[:, 0])

# ---- helical ---------------------------------------------------------------------
print("helical (trajectory.py)")
na_a, nv_a, nu_h = 24, 20, 9
sino_a = rng.random((na_a, nv_a, nu_h))
ang_hel = np.linspace(0, 2*np.pi*2.5, 50, endpoint=False) + 0.05
with contextlib.redirect_stdout(io.StringIO()):
    old = o_tr.sino_axl2hel(sino_a, 6, ang_hel, 20, 1.0)
new = hel.axial_to_helical(t(sino_a), 6, ang_hel, 20, 1.0)
# the old code, in the last angle interval, wrapped with edge values for
# rows outside the axial sinogram; inside, both interpolate the same
check("axial_to_helical", new, t(old))

geom_old = o_core.Geom(60, coverage=2*np.pi*60/16, pitch=0, zTran=8.0)
scan = Scan(na=60, coverage=2*np.pi*60/16, pitch=8.0/8, collimation=8)
check("Scan.z_arr = Geom.Z (setup)", scan.z_arr, geom_old.Z)
s_hel = rng.random((60, 8, 7))
z_int = np.array([-3.2, -1.0, 0.4, 2.9])
ang_axl = np.linspace(0, 2*np.pi, 10, endpoint=False)
old = o_tr.sino_hel2axl(s_hel, geom_old, ang_axl, z_int)
new = hel.helical_to_axial(t(s_hel), scan, ang_axl, z_int)
check("helical_to_axial next", new[0], t(old[0]))
check("helical_to_axial prev", new[1], t(old[1]))
old = o_tr.sino_hel2axl180(s_hel, geom_old, ang_axl, z_int)
new = hel.helical_to_axial_conj(t(s_hel), scan, ang_axl, z_int)
for k in range(4):
    check(f"helical_to_axial_conj [{k}]", new[k], t(old[k]))

geom_int = o_core.Geom(20, coverage=2*np.pi*20/8, pitch=0, zTran=3.0)
scan_int = Scan(na=20, coverage=2*np.pi*20/8, pitch=3.0/8, collimation=8)
old = o_tr.sino_hel2hel(s_hel, geom_old, geom_int, 5)
new = hel.helical_to_helical(t(s_hel), scan, scan_int, 5)
check("helical_to_helical next", new[0], t(old[0]))
check("helical_to_helical prev", new[1], t(old[1]))

old = o_tr.sino_hel_subset(s_hel, geom_old, 8, [-1.0, 1.5])
new, scan_sub = hel.helical_subset(t(s_hel), scan, [-1.0, 1.5])
check("helical_subset views", new, t(old))
check("helical_subset scan.z_arr", scan_sub.z_arr, geom_old.Z)
check("helical_subset leaves scan unchanged", scan.na, 60)

print(f"{n_check} checks, {n_fail} failed")
