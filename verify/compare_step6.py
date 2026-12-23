"""
Compare step 6 (vir.image, vir.phantoms, vir.polyfit2d) with the
original code.

Usage: python -I compare_step6.py ORIG_VIR NEW_SRC DERENZO_CSV MOVED_OUT
    ORIG_VIR      the original vir folder
    NEW_SRC       the new src folder
    DERENZO_CSV   derenzo3d.csv (now kept in the project)
    MOVED_OUT     the moved_out/derenzo folder

Old 2-D images from meshgrid(x, y) are (ny, nx); new ones are (nx, ny).
The dering and ellipse checks need scikit-image (the old code uses it).
"""

import contextlib
import io
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

ORIG, NEW, DERENZO, MOVED = (Path(p) for p in sys.argv[1:5])

tmp = Path(tempfile.mkdtemp())
pkg = tmp/"oldvir"
pkg.mkdir()
(pkg/"core_funcs.py").write_text(
    (ORIG/"core"/"core_funcs.py").read_text(encoding="utf-8"),
    encoding="utf-8")
(pkg/"__init__.py").write_text("from oldvir.core_funcs import *\n")
(pkg/"Data"/"Phantoms").mkdir(parents=True)
shutil.copy(DERENZO, pkg/"Data"/"Phantoms"/"derenzo3d.csv")
sources = {"psf": "psf.py", "fwhm": "fwhm.py", "dering": "dering.py",
           "phantoms": "phantoms.py",
           "image_analysis": "processing/image_analysis.py",
           "transformation": "processing/transformation.py"}
for name, rel in sources.items():
    text = (ORIG/rel).read_text(encoding="utf-8")
    text = text.replace("import vir.psf as psf", "import oldvir.psf as psf")
    text = text.replace("import vir\n", "import oldvir as vir\n")
    text = text.replace("import pylab as py\n", "")
    text = text.replace("import matplotlib.pyplot as plt\n", "")
    text = text.replace("from scipy.ndimage.interpolation import",
                        "from scipy.ndimage import")
    (pkg/f"{name}.py").write_text(text, encoding="utf-8")
sys.path.insert(0, str(tmp))
sys.path.insert(0, str(NEW))
sys.path.insert(0, str(MOVED))

import oldvir.image_analysis as o_ia  # noqa: E402
import oldvir.phantoms as o_ph  # noqa: E402
import oldvir.psf as o_psf  # noqa: E402
import oldvir.transformation as o_tf  # noqa: E402

import vir  # noqa: E402
from vir import phantoms  # noqa: E402
from vir.image import masks, polar, psf, resolution  # noqa: E402

try:
    import oldvir.dering as o_dr  # noqa: E402
    import oldvir.fwhm as o_fw  # noqa: E402
    HAVE_SKIMAGE = True
except ImportError:
    HAVE_SKIMAGE = False
    import importlib.util
    text = (pkg/"fwhm.py").read_text().replace(
        "from skimage.measure import EllipseModel\n", "")
    (pkg/"fwhm_noskimage.py").write_text(text)
    import oldvir.fwhm_noskimage as o_fw  # noqa: E402

from vir.image import dering  # noqa: E402

n_check = 0
n_fail = 0


def check(name, a, b, tol=1e-6):
    """Record one comparison."""
    global n_check, n_fail
    n_check += 1
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.shape != b.shape:
        ok, msg = False, f"shape {a.shape} vs {b.shape}"
    else:
        err = float(np.max(np.abs(a - b))) if a.size else 0.0
        scale = max(1.0, float(np.max(np.abs(b)))) if b.size else 1.0
        ok, msg = err <= tol*scale, f"max diff {err:.3g}"
    if not ok:
        n_fail += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {msg}")


rng = np.random.default_rng(0)
quiet = contextlib.redirect_stdout(io.StringIO())

# ---- psf ---------------------------------------------------------------
print("psf")
x = np.linspace(-3, 4, 11)
check("gaussian_1d", psf.gaussian_1d(x, 0.3, 1.2, 2.0),
      o_psf.gaussianfunc1d(x, 0.3, 1.2, 2.0))
X, Y = np.meshgrid(np.linspace(-3, 3, 9), np.linspace(-2, 2, 7),
                   indexing='ij')
check("gaussian_2d", psf.gaussian_2d((X, Y), 0.2, -0.3, 1.1, 0.6, 0.4, 2),
      o_psf.gaussianfunc2d((X, Y), 0.2, -0.3, 1.1, 0.6, 0.4, 2))
check("gaussian_2d_ortho",
      psf.gaussian_2d_ortho((X, Y), 0.2, -0.3, 1.1, 0.6, 2),
      o_psf.gaussianfunc2d_ortho((X, Y), 0.2, -0.3, 1.1, 0.6, 2))
X3, Y3, Z3 = np.meshgrid(*[np.linspace(-2, 2, 5)]*3, indexing='ij')
args3 = (0.1, -0.2, 0.3, 1.0, 0.7, 1.3, 0.2, 0.3, 0.4, 1.5)
check("gaussian_3d", psf.gaussian_3d((X3, Y3, Z3), *args3),
      o_psf.gaussianfunc3d((X3, Y3, Z3), *args3))
check("gaussian_3d_ortho",
      psf.gaussian_3d_ortho((X3, Y3, Z3), 0.1, -0.2, 0.3, 1, 0.7, 1.3, 2),
      o_psf.gaussianfunc3d_orth0((X3, Y3, Z3), 0.1, -0.2, 0.3, 1, 0.7, 1.3,
                                 2))
check("gaussian_image_1d", psf.gaussian_image_1d(64, 2.0, 4.0),
      o_psf.gaussian1d(2.0, 4.0, None, 64))
check("gaussian_image_2d = old (ny, nx) transposed",
      psf.gaussian_image_2d((40, 30), (2.0, -1.0), (4.0, 2.5), 0.3),
      o_psf.gaussian2d((2.0, -1.0), (4.0, 2.5), 0.3, None, 40, 30).T)
check("gaussian_image_3d = old (ny, nx, nz) with x, y swapped",
      psf.gaussian_image_3d((14, 12, 10), (1.0, -1.0, 0.5), (3, 2, 2.5),
                            (0.1, 0.2, 0.3)),
      o_psf.gaussian3d((1.0, -1.0, 0.5), (3, 2, 2.5), (0.1, 0.2, 0.3), None,
                       14, 12, 10).transpose(1, 0, 2))
imp = psf.gaussian_image_2d((31, 31), (1.3, -2.1), (2.5, 1.6), 0.5, a=1.0)
com_n, sig_n, a_n = psf.impulse_moments(imp)
com_o, sig_o, a_o = o_psf.moments(imp)
check("impulse_moments", np.r_[com_n, sig_n, a_n], np.r_[com_o, sig_o, a_o])
xg = vir.censpace(31)
p_new = psf.fit_gaussian_2d(xg, xg, imp)[0]
p_old = o_psf.fitGaussian2d(xg, xg, imp.T)[0]
check("fit_gaussian_2d (imp[ix, iy]) recovers the Gaussian",
      p_new[[0, 1, 5]], [1.3, -2.1, 1.0], tol=1e-6)
check("old fitGaussian2d (imp[iy, ix]) gives the same centre",
      p_old[[0, 1, 5]], p_new[[0, 1, 5]], tol=1e-6)
# the old centroid crashes for 2-D input under NumPy 2 (axis given as an
# array) and for 1-D input with center=False (it indexes a scalar); its
# 1-D centred path still runs
check("centroid 1-D", psf.centroid(imp[:, 15], 0.5),
      o_ia.centroid(imp[:, 15], 0.5))
pos = (np.arange(31) + 0.5)*0.5 - 0.5*31/2
check("centroid 2-D = weighted mean position", psf.centroid(imp, 0.5),
      (np.average(pos, weights=imp.sum(1)),
       np.average(pos, weights=imp.sum(0))))
k_old = o_psf.LorentzianPSF(3.0, 0.5)
k_new = psf.lorentzian_psf(3.0, 0.5)
n_o = k_old.size
mid = k_new[(k_new.size - n_o)//2:(k_new.size + n_o)//2]
check("lorentzian_psf is wider; its centre = old kernel (renormalised)",
      mid/mid.sum(), k_old)
check("lorentzian_psf reaches eps at the edge",
      k_new[0]/k_new.max(), 1e-3, tol=2e-4)
k_old2 = o_psf.LorentzianPSF(3.0, (0.5, 0.5), dims=2)
k_new2 = psf.lorentzian_psf(3.0, 0.5, ndim=2)
c0 = (k_new2.shape[0] - k_old2.shape[0])//2
mid2 = k_new2[c0:c0 + k_old2.shape[0], c0:c0 + k_old2.shape[1]]
check("lorentzian_psf 2-D centre = old", mid2/mid2.sum(), k_old2)
sharp = rng.random((32, 32)) + 1.0
from scipy.signal import fftconvolve  # noqa: E402
blur = fftconvolve(sharp, psf.gaussian_image_2d((7, 7), sigma=(1, 1)),
                   mode='same')
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    check("estimate_psf (even size)", psf.estimate_psf(sharp, blur, 10),
          o_psf.estimatePSF(sharp, blur, 10))
    # the old crop started at int(n/2 - k/2), one pixel low for odd k
    check("estimate_psf crop is centred (old crop was one pixel low)",
          psf.estimate_psf(sharp, blur, 10, (9, 9))[:-1, :-1],
          o_psf.estimatePSF(sharp, blur, 10, (9, 9))[1:, 1:])
pts = rng.normal(size=(3, 200))
pts /= np.linalg.norm(pts, axis=0)
ex, ey, ez = pts*np.array([[3.0], [2.0], [1.0]]) + np.array([[1], [2], [3]])
coef_n = psf.fit_ellipsoid(ex, ey, ez)
check("fit_ellipsoid", coef_n, o_psf.ls_ellipsoid(ex, ey, ez), tol=1e-8)
c_n, ax_n, _ = psf.ellipsoid_params(coef_n)
c_o, ax_o, _ = o_psf.polyToParams3D(coef_n)
check("ellipsoid_params", np.r_[c_n, np.sort(ax_n)],
      np.r_[c_o, np.sort(ax_o)])
check("ellipsoid_params recovers centre and axes", np.r_[c_n, np.sort(ax_n)],
      [1, 2, 3, 1, 2, 3], tol=1e-8)

# ---- resolution ----------------------------------------------------------
print("resolution (fwhm.py, image_analysis)")
prof = np.exp(-0.5*(np.arange(-12, 13)/3.0)**2)
check("fwhm_edge (monotonic)", resolution.fwhm_edge(prof[:13]),
      o_fw.fwhm_edge_profile(prof[:13]))
check("fwhm_1d", resolution.fwhm_1d(prof), o_fw.fwhm_1d(prof))
flat = np.r_[prof[:12], 1.0, 1.0, prof[13:]]
check("fwhm_1d flat top", resolution.fwhm_1d(flat), o_fw.fwhm_1d(flat))
imp2 = psf.gaussian_image_2d((41, 41), (0.3, -0.4), (3, 2), 0.3, a=1)
check("fwhm_orth 2-D", resolution.fwhm_orth(imp2), o_fw.fwhm_orth(imp2))
imp3 = psf.gaussian_image_3d((21, 21, 21), (0.2, 0.1, -0.3), (2.5, 2, 3),
                             (0.2, 0.1, 0.3), a=1)
check("fwhm_orth 3-D", resolution.fwhm_orth(imp3), o_fw.fwhm_orth(imp3))
check("fwhm_xy = fwhm_orth reversed", resolution.fwhm_orth(imp2)[::-1],
      o_ia.fwhm_xy(imp2), tol=0.02)
p0 = np.array([[20.0, 20.0], [10.0, 5.0]])
p1 = np.array([[35.0, 28.0], [30.0, 30.0]])
check("line_profiles", resolution.line_profiles(imp2, p0, p1, 0.5),
      o_fw.profile_img(imp2, p0, p1, 0.5))
with quiet:
    check("peak_center local = imp_center", resolution.peak_center(imp3),
          o_fw.imp_center(imp3))
check("peak_center max", resolution.peak_center(imp3, "max"),
      o_fw.impulse_center(imp3, 0))
imp3_in = imp3.copy()
check("peak_center com", resolution.peak_center(imp3, "com"),
      o_fw.impulse_center(imp3.copy(), 1))
check("peak_center does not modify its input", imp3, imp3_in)
with quiet:
    pr_o, an_o = o_fw.impulse_profile(imp2, samples=64, angles=True)
pr_n, an_n = resolution.radial_profiles(imp2, 64)
check("radial_profiles 2-D", pr_n, pr_o)
check("radial_profiles 2-D angles", an_n, an_o)
with quiet:
    pr_o, an_o = o_fw.impulse_profile(imp3, samples=64, angles=True)
pr_n, an_n = resolution.radial_profiles(imp3, 64)
check("radial_profiles 3-D", pr_n, pr_o)
noisy = prof[12:] + 0.02*np.sin(np.arange(13))
with quiet, warnings.catch_warnings():
    warnings.simplefilter("ignore")
    check("clean_profile", resolution.clean_profile(noisy),
          o_fw.norm_profile(noisy.copy()))
with quiet, warnings.catch_warnings():
    warnings.simplefilter("ignore")
    r_n, _ = resolution.fwhm_radii(imp3, 64)
    pr_o = o_fw.impulse_profile(imp3, samples=64)
    r_o = o_fw.fwhm_edge_profiles(pr_o)
    check("fwhm_radii", r_n, r_o)
    check("fwhm_surface_area", resolution.fwhm_surface_area(imp3, 128),
          o_fw.impulse_characteristics(imp3), tol=1e-8)
imp_off = np.pad(imp2, ((3, 0), (0, 5)))
check("pad_to_peak", resolution.pad_to_peak(imp_off),
      o_fw.pad_image(imp_off))
check("fwhm_rotated (rad) = fwhm_ang (deg)",
      resolution.fwhm_rotated(imp2, np.radians([0, 30, 75])),
      o_fw.fwhm_ang(imp2, [0, 30, 75]))
check("fwhm_rotated 3-D",
      resolution.fwhm_rotated(imp3, np.radians([10, 20, 30])),
      o_fw.fwhm_ang(imp3, [10, 20, 30]))
check("fwhm_contour_2d (n_ang) = fwhm_pts",
      np.array(resolution.fwhm_contour_2d(imp2, 7)),
      np.array(o_fw.fwhm_pts(imp2, 7)))
x_r = vir.censpace(41)
check("values_on_circle = interp_polar_values",
      polar.values_on_circle(imp2, 7.5, (18.0, 21.0), 50, 1.5, 0.2),
      o_ia.interp_polar_values(imp2, 7.5, (18.0, 21.0), 50, 1.5, 0.2))
# scikit-image 0.26's EllipseModel fails on these points (TypeError on a
# complex phase), so the old fit_error_ellipse cannot serve as reference:
# check against the known ellipse instead
true = (3.0, -2.0, 5.0, 2.0, 0.6)
exx, eyy = resolution.ellipse_points(true, 40)
check("fit_ellipse recovers an exact ellipse", resolution.fit_ellipse(exx, eyy),
      true, tol=1e-9)
exx = exx + rng.normal(0, 0.05, exx.size)
eyy = eyy + rng.normal(0, 0.05, eyy.size)
check("fit_ellipse with noise 0.05", resolution.fit_ellipse(exx, eyy), true,
      tol=0.03)
t_par = np.linspace(0, 2*np.pi, 50)
c, s_ = np.cos(0.6), np.sin(0.6)
check("ellipse_points = EllipseModel.predict_xy formula",
      np.array(resolution.ellipse_points(true, 50)),
      [3 + 5*c*np.cos(t_par) - 2*s_*np.sin(t_par),
       -2 + 5*s_*np.cos(t_par) + 2*c*np.sin(t_par)])
if not HAVE_SKIMAGE:
    print("skip dering checks: scikit-image not installed")

# ---- polar and dering --------------------------------------------------------
print("polar, dering, core")
r_n, a_n = polar.polar_coords((24, 24))
check("polar_coords r = MakeRadiusImage", r_n,
      o_tf.MakeRadiusImage((24, 24)))
check("polar_coords angle = MakePhiImage transposed", a_n,
      o_tf.MakePhiImage((24, 24)).T)
if HAVE_SKIMAGE:
    from skimage.transform import warp_polar
    img = rng.random((48, 48))
    pol_old = warp_polar(img, output_shape=[360, 34])
    pol_new = polar.cart_to_polar(img, 360, 34)
    # skimage angles run from the column axis; vir's from axis 0. With
    # n_ang divisible by 4 the sample points are the same, row i <->
    # row (90 - i) mod 360
    perm = (90 - np.arange(360)) % 360
    check("cart_to_polar = warp_polar (rows permuted)", pol_new[perm],
          pol_old)
    yy, xx = np.mgrid[0:96, 0:96]
    slab = (np.hypot(xx - 47.5, yy - 47.5) < 40)*100.0
    rings = sum(8.0*(np.abs(np.hypot(xx - 47.5, yy - 47.5) - rr) < 0.7)
                for rr in (12, 22, 31))
    noisy_img = slab + rings + rng.normal(0, 2, slab.shape)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        old = o_dr.dering(noisy_img)
    new = dering.dering(noisy_img)
    inner = np.hypot(xx - 47.5, yy - 47.5) < 38
    print(f"     dering ring residual (|result - slab| in the object): "
          f"old {np.abs(old - slab)[inner].mean():.3f}, "
          f"new {np.abs(new - slab)[inner].mean():.3f}, "
          f"input {np.abs(noisy_img - slab)[inner].mean():.3f}")
    # the old forward and inverse polar maps were half a pixel apart; the
    # fixed version should remove the rings at least as well
    check("dering: new residual <= old residual",
          max(np.abs(new - slab)[inner].mean()
              - np.abs(old - slab)[inner].mean(), 0.0), 0.0)
xs = np.linspace(-1, 1, 6)
ys = np.linspace(0, 2, 5)
XX, YY = np.meshgrid(xs, ys)                # old layout (ny, nx)
zz = 1 + 2*XX - YY**2 + 0.3*XX*YY
c_o = o_ia.polyfit2d(xs, ys, zz, 2, 2)[0]
c_n = vir.polyfit2d(xs, ys, zz.T, 2, 2)[0]
# the old loop stored the x^i y^j coefficient at [j, i]
check("polyfit2d (z[ix, iy]) = old (z[iy, ix]), coefficients transposed",
      c_n.reshape(3, 3), c_o.reshape(3, 3).T, tol=1e-8)
check("polyfit2d works with kx != ky",
      np.polynomial.polynomial.polygrid2d(
          xs, ys, vir.polyfit2d(xs, ys, zz.T, 1, 2)[0].reshape(2, 3)), zz.T,
      tol=1e-8)

# ---- phantoms and masks --------------------------------------------------------
print("phantoms, masks")
table = np.loadtxt(DERENZO, delimiter=',')
from derenzo import derenzo_spheres  # noqa: E402
check("moved-out derenzo_spheres(table) = DerenzoPhantomSpheres",
      derenzo_spheres(table, 12.0, 1.5, 2.0),
      o_ph.DerenzoPhantomSpheres(2.0, 12.0, 1.5))
S = np.array([[1.0, -2.0, 0.5, 3.0, 1.0], [-3.0, 2.0, -1.0, 2.0, 2.0]])
ph_o = o_ph.Phantom(S)
ph_n = phantoms.Phantom(S)
check("Phantom.extent", np.r_[ph_n.extent()], np.r_[ph_o.sphereExtent()])
check("Phantom.min_detector (pow2)", ph_n.min_detector((0.5, 0.5)),
      ph_o.minDetectorElems((0.5, 0.5)))
check("Phantom.min_detector fixes ceil(dz)/dv -> ceil(dz/dv)",
      ph_n.min_detector((0.7, 0.7), pow2=False),
      [np.ceil(9/0.7), np.ceil(6.5/0.7)])
shape = (20, 18, 16)
check("sphere_mask = discrete_sphere (index centre n/2 - 0.5 + c)",
      masks.sphere_mask(shape, 5.3, np.array(shape)/2 - 0.5
                        + np.array([1.2, -0.7, 0.4])),
      o_ph.discrete_sphere(shape, (1.2, -0.7, 0.4), 5.3))
check("circle_mask = discrete_circle(upsample=1)",
      masks.circle_mask((20, 18), 5.3, (9.5 + 1.2, 8.5 - 0.7)),
      o_ph.discrete_circle((20, 18), (1.2, -0.7), 5.3))
fine = o_ph.discrete_circle((20, 18), (1.2, -0.7), 5.3, upsample=16)
exact = phantoms.voxelize_circle((1.2, -0.7, 5.3), (20, 18))
check("voxelize_circle ~ discrete_circle(upsample=16)", exact, fine,
      tol=0.05)

print(f"{n_check} checks, {n_fail} failed")
