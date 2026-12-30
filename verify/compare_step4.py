"""
Compare step 4 (vir.proj, vir.recon) with the original code.

Usage: python -I compare_step4.py ORIG_VIR NEW_SRC MOVED_OUT
    ORIG_VIR    the original vir folder (with proj/, filtration.py,
                intersection_sino.py)
    NEW_SRC     the new src folder
    MOVED_OUT   the moved_out/pyramid folder
Runs without numba (slowly) or with it.

The old 3-D projectors and analytic sinograms were (na, nu, nv) (rd's
square geometry (4, p, z, nu, nv)); the new ones are (na, nv, nu), so old
results are compared through sw(), which swaps the last two axes. The old
dd and analytic square sinograms were (p, z, nv, nu, 4). The square
geometry left vir: side k of it is the new line geometry applied to
np.rot90(vol, -k, axes=(0, 1)), with sources at censpace(nsrc, dsrc,
ssrc), which is how it is checked here.
"""

import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np

ORIG, NEW, MOVED = (Path(p) for p in sys.argv[1:4])

# The original proj modules import vir.proj; load them as oldvir.proj
tmp = Path(tempfile.mkdtemp())
(tmp/"oldvir"/"proj").mkdir(parents=True)
(tmp/"oldvir"/"__init__.py").write_text("")
(tmp/"oldvir"/"proj"/"__init__.py").write_text("")
for name in ("pf", "rd", "pd", "dd", "analytic_sino"):
    text = (ORIG/"proj"/f"{name}.py").read_text(encoding="utf-8")
    (tmp/"oldvir"/"proj"/f"{name}.py").write_text(
        text.replace("vir.proj", "oldvir.proj"), encoding="utf-8")
sys.path.insert(0, str(tmp))
sys.path.insert(0, str(NEW))
sys.path.insert(0, str(MOVED))

import oldvir.proj.analytic_sino as o_as  # noqa: E402
import oldvir.proj.dd as o_dd  # noqa: E402
import oldvir.proj.pd as o_pd  # noqa: E402
import oldvir.proj.rd as o_rd  # noqa: E402

from vir import phantoms
from vir.proj import analytic_sino as asn  # noqa: E402
from vir.proj import dd, pd, pf, rd  # noqa: E402
from vir.recon import filtration, sirt  # noqa: E402

o_ft = {}
exec((ORIG/"filtration.py").read_text(encoding="utf-8"), o_ft)

n_check = 0
n_fail = 0


def sw(x):
    """Swap the last two axes: old (..., nu, nv) <-> new (..., nv, nu)."""
    return np.swapaxes(np.asarray(x), -1, -2)


def check(name, a, b, tol=1e-6):
    """Record one comparison."""
    global n_check, n_fail
    n_check += 1
    err = float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))
    ok = err <= tol*max(1.0, float(np.max(np.abs(b))))
    if not ok:
        n_fail += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}: max diff {err:.3g}")


rng = np.random.default_rng(0)
ang = np.linspace(0, 2*np.pi, 7, endpoint=False) + 0.1
img = rng.random((12, 10)).astype(np.float32)
vol = rng.random((8, 8, 6)).astype(np.float32)
DSO, DSD = 30.0, 50.0

# ---- projectors: same numbers, new names ----------------------------------
print("projectors")
for new, old, label in [(rd.rd_fp_par_2d, o_rd.aw_fp_par_2d, "rd"),
                        (pd.pd_fp_par_2d, o_pd.pd_fp_par_2d, "pd"),
                        (dd.dd_fp_par_2d, o_dd.dd_fp_par_2d, "dd")]:
    check(f"{label} fp par", new(img, ang, 17, 0.9, 0.3),
          old(img, ang, 17, 0.9, 0.3))
for new, old, label in [(rd.rd_bp_par_2d, o_rd.aw_bp_par_2d, "rd"),
                        (pd.pd_bp_par_2d, o_pd.pd_bp_par_2d, "pd"),
                        (dd.dd_bp_par_2d, o_dd.dd_bp_par_2d, "dd")]:
    s = rng.random((7, 17))
    check(f"{label} bp par", new(s, ang, img.shape, 0.9, 0.3),
          old(s, ang, img.shape, 0.9, 0.3))
for new, old, label in [(rd.rd_fp_fan_2d, o_rd.aw_fp_fan_2d, "rd"),
                        (pd.pd_fp_fan_2d, o_pd.pd_fp_fan_2d, "pd"),
                        (dd.dd_fp_fan_2d, o_dd.dd_fp_fan_2d, "dd")]:
    check(f"{label} fp fan", new(img, ang, 17, DSO, DSD, 1.3),
          old(img, ang, 17, DSO, DSD, 1.3))
for new, old, label in [(rd.rd_bp_fan_2d, o_rd.aw_bp_fan_2d, "rd"),
                        (pd.pd_bp_fan_2d, o_pd.pd_bp_fan_2d, "pd"),
                        (dd.dd_bp_fan_2d, o_dd.dd_bp_fan_2d, "dd")]:
    s = rng.random((7, 17))
    check(f"{label} bp fan", new(s, ang, img.shape, DSO, DSD, 1.3),
          old(s, ang, img.shape, DSO, DSD, 1.3))
for new, old, label in [(rd.rd_fp_cone_3d, o_rd.aw_fp_cone_3d, "rd"),
                        (pd.pd_fp_cone_3d, o_pd.pd_fp_cone_3d, "pd"),
                        (dd.dd_fp_cone_3d, o_dd.dd_fp_cone_3d, "dd")]:
    check(f"{label} fp cone", new(vol, ang[:3], 11, 9, DSO, DSD, 1.4, 1.2),
          sw(old(vol, ang[:3], 11, 9, DSO, DSD, 1.4, 1.2)))
for new, old, label in [(rd.rd_bp_cone_3d, o_rd.aw_bp_cone_3d, "rd"),
                        (pd.pd_bp_cone_3d, o_pd.pd_bp_cone_3d, "pd"),
                        (dd.dd_bp_cone_3d, o_dd.dd_bp_cone_3d, "dd")]:
    s = rng.random((3, 9, 11))
    check(f"{label} bp cone", new(s, ang[:3], vol.shape, DSO, DSD, 1.4, 1.2),
          old(sw(s), ang[:3], vol.shape, DSO, DSD, 1.4, 1.2))
check("dd fp cone upsample=2 (was sample=2)",
      dd.dd_fp_cone_3d(vol, ang[:2], 11, 9, DSO, DSD, upsample=2),
      sw(o_dd.dd_fp_cone_3d(vol, ang[:2], 11, 9, DSO, DSD, sample=2)))

sq = dict(du=1.1, dv=1.2, dsrc_p=0.7, dsrc_z=0.9, su=0.2, sv=0.1,
          ssrc_p=0.3, ssrc_z=-0.2)
args = (9, 7, 5, 3, 20.0, 35.0)
ln = dict(du=1.1, dv=1.2, su=0.2, sv=0.1)
src = (pf.censpace(5, 0.7, 0.3), pf.censpace(3, 0.9, -0.2))


def rot(x, k):
    """Volume seen from side k of the old square geometry."""
    return np.rot90(x, -k, axes=(0, 1))


def square(fp, x, *a, **kw):
    """Old square layout (4, p, z, nv, nu) from four line calls."""
    return np.stack([fp(rot(x, k), *a, **kw) for k in range(4)])


s_old = o_dd.dd_fp_square(vol, *args, **sq)
check("dd fp line x4 (rot90 -k) = old square, side axis first",
      square(dd.dd_fp_line, vol, 9, 7, *src, 20.0, 35.0, **ln),
      np.moveaxis(s_old, 4, 0))
check("dd bp line x4 = old dd_bp_square",
      sum(np.rot90(dd.dd_bp_line(np.moveaxis(s_old, 4, 0)[k], vol.shape,
                                 *src, 20.0, 35.0, norm=False, **ln), k,
                   axes=(0, 1)) for k in range(4)),
      o_dd.dd_bp_square(s_old, vol.shape, 20.0, 35.0, norm=False, **sq))
check("rd fp line x4 = old (4,p,z,nu,nv) swapped",
      square(rd.rd_fp_line, vol, 9, 7, *src, 20.0, 35.0, **ln),
      sw(o_rd.aw_fp_square(vol, *args, **sq)))

# ---- analytic sinograms ------------------------------------------------------
print("analytic_sino")
u = np.linspace(-7, 7, 15)
v = np.linspace(-4, 4, 9)
C = (1.5, -2.0, 3.0)
S = (1.0, -1.5, 0.5, 3.0)
for n_sub in (1, 3):
    check(f"circle par n_sub={n_sub}",
          asn.circle_sino_par_2d(C, ang, u, n_sub=n_sub, rho=2.0),
          o_as.analytic_sino_circle_par((*C, 2.0), ang, u, n_sub=n_sub))
    check(f"circle fan n_sub={n_sub}",
          asn.circle_sino_fan_2d(C, ang, u, DSO, DSD, n_sub=n_sub),
          o_as.analytic_sino_circle_fan(C, ang, u, DSO, DSD, n_sub=n_sub))
    check(f"sphere cone n_sub={n_sub}",
          asn.sphere_sino_cone_3d(S, ang, u, v, DSO, DSD, n_sub=n_sub),
          sw(o_as.analytic_sino_sphere_cone(S, ang, u, v, DSO, DSD,
                                            n_sub=n_sub)))
check("sphere line = old square side 0",
      asn.sphere_sino_line(S, 9, 7, *src, 20.0, 35.0, **ln, n_sub=2),
      o_as.analytic_sino_sphere_square(S, *args, **sq, n_sub=2)[..., 0])
P = asn.box_planes((0.5, -1, 0.3), (4, 3, 2.5))
check("cube_planes -> box_planes", P,
      o_as.cube_planes((0.5, -1, 0.3), (4, 3, 2.5)))
check("polyhedron cone", asn.polyhedron_sino_cone_3d(P, ang, u, v, DSO, DSD,
                                                     n_sub=2),
      sw(o_as.analytic_sino_polyhedron_cone(P, ang, u, v, DSO, DSD,
                                            n_sub=2)))
check("polyhedron par", asn.polyhedron_sino_par_3d(P, ang, u, v, n_sub=2),
      sw(o_as.analytic_sino_polyhedron_par(P, ang, u, v, n_sub=2)))
check("polyhedron line = old square side 0",
      asn.polyhedron_sino_line(P, 9, 7, *src, 20.0, 35.0, **ln),
      o_as.analytic_sino_polyhedron_square(P, *args, **sq)[..., 0])
u_bnd = np.linspace(-8, 8, 9)
v_bnd = np.linspace(-5, 5, 6)
check("polyhedron frustum volume",
      asn.polyhedron_volume_cone_3d(P, ang[:3], u_bnd, v_bnd, DSO, DSD),
      sw(o_as.analytic_sino_polyhedron_cone_vol(P, ang[:3], u_bnd, v_bnd,
                                                DSO, DSD)))
t = 0.7
frame = (np.array([DSO*np.cos(t), DSO*np.sin(t), 0]),
         np.array([-(DSD - DSO)*np.cos(t), -(DSD - DSO)*np.sin(t), 0]))
hats = (np.array([-np.sin(t), np.cos(t), 0]), np.array([0, 0, 1.0]))
check("sphere frustum volume",
      asn.sphere_frustum_volume(S, *frame, u_bnd, v_bnd, *hats),
      sw(o_as.analytic_sino_sphere_frustum_vol(*frame, u_bnd, v_bnd, *hats,
                                               S)))
pt_det = o_as.detector_grid(frame[1], u[:5], v[:4], *hats)   # (nu, nv, 3)
check("sphere mean chords (was sphere_gen_vol), pt_det (nv, nu, 3)",
      asn.sphere_mean_chords(S, frame[0], np.swapaxes(pt_det, 0, 1), *hats,
                             1.0, 1.0, spot_size=(0.4, 0.2)),
      sw(o_as.analytic_sino_sphere_gen_vol(frame[0], pt_det, *hats, 1.0,
                                           1.0, S, src_size=(0.4, 0.2))))
check("sphere cone pixel average (was sphere_cone_vol)",
      asn.sphere_sino_cone_3d(S, ang[:2], u, v, DSO, DSD, n_sub=4),
      sw(o_as.analytic_sino_sphere_cone_vol(S, ang[:2], u, v, DSO, DSD)))
check("voxelize_sphere", phantoms.voxelize_sphere(S, (12, 12, 10), 0.8, rho=2.0),
      o_as.discretized_sphere_exact((*S, 2.0), 12, 12, 10, 0.8))
check("voxelize_sphere approx",
      phantoms.voxelize_sphere(S, (12, 12, 10), 0.8, approx=True),
      o_as.discretized_sphere_approx(S, 12, 12, 10, 0.8))
check("voxelize_circle", phantoms.voxelize_circle(C, (14, 12), 0.9),
      o_as.discretized_circle_exact(C, 14, 12, 0.9))

# ---- intersection_sino: old angle and detector conventions -------------------
print("intersection_sino (old view and column conventions)")
_spec = importlib.util.spec_from_file_location("old_ag",
                                               ORIG/"analytic_geom.py")
old_ag = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(old_ag)
o_is = {"ag": old_ag}
src = (ORIG/"intersection_sino.py").read_text(encoding="utf-8")
src = "\n".join(l for l in src.splitlines()
                if not l.startswith(("import vir", "import matplotlib",
                                     "from mpl_toolkits", "from scipy")))
exec(src, o_is)
views = np.linspace(0, 2*np.pi, 11, endpoint=False) + 0.2
cols = np.linspace(-6, 6, 13)
check("AnalyticSinoParSphere2D(view, xi) = circle_sino_par_2d(pi - view, "
      "xi)", asn.circle_sino_par_2d(C, np.pi - views, cols),
      o_is["AnalyticSinoParSphere2D"](np.array(C), views, cols))
rows = np.linspace(-3, 3, 7)
check("AnalyticSinoParSphere3D(view, rows, cols) = sphere_sino_par_3d("
      "pi - view, cols, -rows): old z sign bug",
      asn.sphere_sino_par_3d(S, np.pi - views, cols, -rows),
      o_is["AnalyticSinoParSphere3D"](np.array(S), views, rows, cols))
gam = np.linspace(-0.2, 0.2, 13)
check("AnalyticSinoFanSphere(view, gamma) = circle_sino_fan_2d(pi - view, "
      "DSD*tan(gamma))",
      asn.circle_sino_fan_2d(C, np.pi - views, DSO*np.tan(gam), DSO, DSO),
      o_is["AnalyticSinoFanSphere"](np.array(C), views, gam, DSO))

# ---- filtration ---------------------------------------------------------------
print("filtration")
for real in (True, False):
    check(f"ramp_filter real_space={real}",
          filtration.ramp_filter(60, 0.7, 0.4, real_space=real),
          o_ft["ramp_filter"](60, 0.7, 0.4, real_space=real))
H, f = filtration.ramp_filter(60, 0.7, return_freq=True)
for w in ("hann", "hamming", "blackman", "shepp-logan", "cosine",
          "gaussian"):
    check(f"window {w}", filtration.window_filter(H, f, 0.7, w, 0.4),
          o_ft["window_filter"](H, f, 0.7, w, 0.4))
s = rng.random((5, 60))
check("filter_sino", filtration.filter_sino(s, 0.7, "hann", 0.4),
      o_ft["filter_sino"](s, 0.7, "hann", 0.4))

# ---- SIRT against the loop of iter/sirt_dd.py ---------------------------------
print("sirt")
v3 = np.zeros((8, 8, 6), np.float32)
v3[2:6, 3:6, 1:4] = 1
geo = (11, 8, 6, 3, 12.0, 22.0)
kw = dict(du=1.0, dv=1.0, dsrc_p=0.7, dsrc_z=0.9, sv=0.5, ssrc_z=-0.3)
src3 = (pf.censpace(6, 0.7, 0.0), pf.censpace(3, 0.9, -0.3))
ln3 = dict(du=1.0, dv=1.0, sv=0.5)
sino_o = o_dd.dd_fp_square(v3, *geo, **kw)
w_s = o_dd.dd_fp_square(np.ones_like(v3), *geo, **kw)
w_i = o_dd.dd_bp_square(np.ones(sino_o.shape, np.float32), v3.shape, 12.0,
                        22.0, **kw)
x = np.zeros(v3.shape, np.float32) + 1e-5
for _ in range(1, 5):          # the old loop ran iters - 1 times
    e = o_dd.dd_fp_square(x, *geo, **kw)
    e = np.where(w_s != 0, (sino_o - e)/np.where(w_s != 0, w_s, 1), e)
    upd = o_dd.dd_bp_square(e, v3.shape, 12.0, 22.0, **kw)
    x = x + np.where(w_i != 0, upd/np.where(w_i != 0, w_i, 1), upd)


def fp_sq(im):
    return square(dd.dd_fp_line, im, 11, 8, *src3, 12.0, 22.0, **ln3)


def bp_sq(sn):
    return sum(np.rot90(dd.dd_bp_line(sn[k], v3.shape, *src3, 12.0, 22.0,
                                      norm=False, **ln3), k, axes=(0, 1))
               for k in range(4))


new = sirt.sirt(fp_sq(v3), fp_sq, bp_sq, v3.shape, n_iter=4,
                img0=np.full(v3.shape, 1e-5))
check("sirt (n_iter=4, img0=1e-5) = old sirt(iters=5)", new, x, tol=1e-5)

print(f"{n_check} checks, {n_fail} failed")
