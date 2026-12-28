"""
Compare the old vir comp_vision.py with its new homes: vir.affine
(homography_matrix, warp_homography) and vir.image.resolution
(filter_sobel). Also checks that vir.affine.rotation_matrix's default is
unchanged from the old rotateMat.

The old code works on (column, row) coordinates, the new on (i0, i1) =
(row, column), so an old matrix M corresponds to P @ M @ P with P swapping
the first two coordinates.

Usage: python -I compare_comp_vision.py COMP_VISION_PY ORIG_VIR NEW_SRC
    COMP_VISION_PY   the old comp_vision.py (needs scikit-image)
    ORIG_VIR         the original vir folder (for affine_transforms.py)
    NEW_SRC          the new src folder
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np

OLD_CV, ORIG, NEW = (Path(p) for p in sys.argv[1:4])
sys.path.insert(0, str(NEW))

import vir  # noqa: E402
from vir import affine  # noqa: E402
from vir.image import resolution  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


old = load("old_cv", OLD_CV)
old_aff = load("old_aff", ORIG/"affine_transforms.py")

n_fail = 0
n_check = 0


def check(name, a, b, tol=1e-10):
    global n_fail, n_check
    n_check += 1
    err = np.max(np.abs(np.asarray(a, float) - np.asarray(b, float)))
    ok = err <= tol
    n_fail += not ok
    print(("ok   " if ok else "FAIL ") + f"{name}: max diff {err:.2e}")


P = np.array([[0.0, 1, 0], [1, 0, 0], [0, 0, 1]])
rng = np.random.default_rng(3)
img = rng.random((40, 52))
img[10:25, 15:40] += 2.0

# Sobel
check("sobel2d magnitude = filter_sobel", old.sobel2d(img),
      resolution.filter_sobel(img))
dx, dy = old.sobel2d(img, mag=False)
gx, gy = resolution.filter_sobel(img, magnitude=False)
check("sobel2d gradients = filter_sobel(magnitude=False)",
      np.stack([dx, dy]), np.stack([gx, gy]))

# hmat -> homography_matrix: old angles in degrees about (col, row, z);
# with at most one tilt, ang = -radians(phi, psi, theta). Old c and t were
# divided by f inside hmat, so new pt_c = c/f and t_vec = t/f.
cases = [
    dict(theta=17.0),
    dict(theta=-30.0, c=(19.5, 25.5)),
    dict(phi=0.02, c=(19.5, 25.5), f=(0.05, 0.05)),
    dict(psi=0.03, c=(10.0, 30.0), f=(0.04, 0.06)),
    dict(theta=12.0, phi=0.01, c=(19.5, 25.5), s=(1.1, 0.9),
         t=(2.0, -3.0), f=(0.05, 0.02)),
]
for kw in cases:
    kw_old = dict(kw)
    H_old = P @ old.hmat(**kw_old) @ P
    # old f is (col, row); old c and t are in focal-scaled units
    f = np.broadcast_to(kw.get("f", (1.0, 1.0)), (2,))[::-1]
    H_new = affine.homography_matrix(
        t_vec=np.asarray(kw.get("t", (0.0, 0.0)))/f,
        ang=-np.radians([kw.get("phi", 0.0), kw.get("psi", 0.0),
                         kw.get("theta", 0.0)]),
        pt_c=np.asarray(kw.get("c", 0.0))/f, scale=kw.get("s", 1.0),
        focal=f)
    check(f"hmat({kw}) = homography_matrix", H_old/H_old[2, 2],
          H_new/H_new[2, 2])

# warp -> warp_homography, perspective and affine
for kw in cases[1:]:
    M_old = old.hmat(**kw)
    check(f"warp(hmat({kw})) = warp_homography",
          old.warp(img, M_old), affine.warp_homography(img, P @ M_old @ P),
          tol=1e-9)

# rotation_matrix default unchanged from rotateMat (three angles, centre)
ang = (0.1, -0.2, 0.3)
pt_c = np.array([3.0, 4.0, 5.0])
check("rotation_matrix default = rotateMat default",
      old_aff.rotateMat(ang, center=pt_c), affine.rotation_matrix(ang, pt_c),
      tol=1e-6)
from scipy.spatial.transform import Rotation  # noqa: E402
R_ext = Rotation.from_euler("xyz", ang).as_matrix()
check("rotation_matrix(extrinsic=True) is extrinsic",
      affine.rotation_matrix(ang, extrinsic=True), R_ext, tol=1e-6)

print(f"{n_check} checks, {n_fail} failed")
sys.exit(n_fail > 0)
