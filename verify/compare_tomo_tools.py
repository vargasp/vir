"""
Compare the vir functions moved from tomo-tools with the tomo-tools
originals, on the same inputs.

    python verify/compare_tomo_tools.py <original tomo-tools/src> <vir src>

The original tree must be the tomo-tools source before it was pointed at
vir. Prints one line per check and exits with status 1 if any fails.
"""

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

TT_SRC, VIR_SRC = (Path(p).resolve() for p in sys.argv[1:3])
sys.path.insert(0, str(VIR_SRC))
sys.path.insert(1, str(TT_SRC))

import vir                                                   # noqa: E402
from vir.image import masks, quality, registration as reg    # noqa: E402
from vir.sino import rotation as rot, stripes                # noqa: E402
from tomo_tools.libraries import (calibration as t_cal,      # noqa: E402
                                  consistency as t_con,
                                  diagnostics as t_diag,
                                  flatfield as t_ff, recon as t_rec,
                                  stripe_removal as t_str,
                                  survey as t_sur)

assert "vir" not in Path(t_rec.__file__).read_text(), \
    "pass the original tomo-tools source, not the one that calls vir"

rng = np.random.default_rng(11)
n_check = n_fail = 0


def check(name, new, old, tol=1e-6):
    """Compare (nested) results; print and count."""
    global n_check, n_fail
    n_check += 1
    try:
        ok = _same(new, old, tol)
    except Exception as err:                       # shape mismatch etc.
        ok, msg = False, repr(err)
    else:
        msg = ""
    if not ok:
        n_fail += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name} {msg}")


def _same(a, b, tol):
    if a is None or b is None:
        return a is b
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(_same(x, y, tol)
                                        for x, y in zip(a, b))
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        raise ValueError(f"shapes {a.shape} vs {b.shape}")
    if a.dtype == bool:
        return bool(np.array_equal(a, b))
    return bool(np.allclose(a, b, rtol=tol, atol=tol, equal_nan=True))


def texture(shape, sigma=2.0):
    return ndi.gaussian_filter(rng.standard_normal(shape), sigma)


# ---- centre and slice metrics ------------------------------------------
from vir.proj import analytic_sino as asn                    # noqa: E402
nu = 181
for mode, cov in (("conjugate_360", 2*np.pi), ("180", np.pi)):
    ang = np.linspace(0, cov, 240, endpoint=False)
    u = vir.censpace(nu, 1.0, 2.7)
    sino = sum(asn.circle_sino_par_2d(C, ang, u) for C in
               ((20.0, -10.0, 15.0), (-30.0, 25.0, 6.0)))
    sino = sino + rng.normal(0, 0.05, sino.shape)
    old = t_rec.opposed_center(sino, mode)
    check(f"opposed_center {mode}", rot.opposed_center(sino, ang),
          (old["center"], old["ncc"], old["n_pairs"]))

img = texture((150, 150), 3.0) + 0.1
check("sharpness", quality.sharpness(img), t_rec.sharpness(img))
m_old = t_con.slice_metrics(img)
check("slice_metrics negativity", quality.negativity(img),
      m_old["negativity"])
check("slice_metrics entropy", quality.histogram_entropy(img),
      m_old["entropy"])
check("ring_level", quality.ring_level(img), t_str.ring_level(img))

# ---- sinogram noise and stripes ------------------------------------------
s2 = rng.normal(0, 0.05, (300, 160)) + rng.normal(0, 0.01, 160)
check("noise_sigma", stripes.noise_sigma(s2), t_str.noise_sigma(s2))
check("stripe_profile", stripes.stripe_profile(s2),
      t_str.stripe_profile(s2))
noise = t_str.noise_sigma(s2)
check("stripe_level (diagnostics)", stripes.stripe_level(s2, noise),
      t_diag.stripe_level(s2, noise))
check("stripe_level, no noise", stripes.stripe_level(s2),
      t_diag.stripe_level(s2))
check("mad = robust_std", vir.robust_std(s2), t_diag.mad(s2))

# ---- flat-field helpers ---------------------------------------------------
flat = 1000 + rng.normal(0, 5, (80, 90))
flat[[5, 30, 61], [7, 44, 80]] = (3000, 50, 1600)
check("defect_mask = outlier_mask", masks.outlier_mask(flat),
      t_ff.defect_mask(flat))
mk = t_ff.defect_mask(flat)
check("repair = fill_masked", masks.fill_masked(flat, mk),
      t_ff.repair(flat, mk))
a = texture((96, 112))
check("_bp = bandpass", reg.bandpass(a), t_ff._bp(a))
check("_bp = bandpass (sigmas)", reg.bandpass(a, 2.0, 9.0),
      t_ff._bp(a, 2.0, 9.0))
b = ndi.shift(a, (2.3, -4.1), order=3, mode='wrap')
check("_phase_shift = phase_correlation", reg.phase_correlation(a, b),
      t_ff._phase_shift(a, b))

# ---- registration ---------------------------------------------------------
A = texture((128, 140))
B = ndi.shift(A, (1.37, -2.61), order=3, mode='nearest')
check("_patch_shift = patch_shift",
      reg.patch_shift(A[20:84, 30:94], B[20:84, 30:94], 8),
      t_cal._patch_shift(A[20:84, 30:94], B[20:84, 30:94], 8))
check("_patch_shift beyond max_shift", reg.patch_shift(A, B, 2),
      t_cal._patch_shift(A, B, 2))
for patch in (48, (40, 56)):
    check(f"refined_shift patch={patch}",
          reg.refined_shift(A, B, 32, 40, patch, 6),
          t_cal.refined_shift(A, B, 32, 40, patch, 6))
mA = np.ones_like(A, dtype=bool)
mA[:, :9] = False
mB = rng.random(A.shape) > 0.1
check("_masked_ncc_fft = masked_ncc", reg.masked_ncc(A, mA, B, mB),
      t_cal._masked_ncc_fft(A, mA, B, mB))
v = np.arange(300.0)
pa = np.sin(v/7) + 0.3*rng.standard_normal(v.size)
pb = np.roll(pa, 3) + 0.05*rng.standard_normal(v.size)
check("profile_shift", reg.profile_shift(pa, pb, 2.0, 6.0),
      t_con.profile_shift(pa, pb, 2.0, 6.0))
check("profile_shift no overlap", reg.profile_shift(pa[:20], pb[:20]),
      t_con.profile_shift(pa[:20], pb[:20], 0.0))

# ---- fits ------------------------------------------------------------------
o = np.linspace(-4, 4, 17)
y = 1 + 2*np.sqrt((o - 0.7)**2 + 0.4**2) + rng.normal(0, 0.02, o.size)
check("fit_vee", vir.fit_vee(o, y), t_con.fit_vee(o, y))
check("fit_vee maximum", vir.fit_vee(o, -y, minimum=False),
      t_con.fit_vee(o, -y, minimum=False))
check("fit_vee edge", vir.fit_vee(o, o), t_con.fit_vee(o, o))
ms = np.arange(-6, 7, dtype=float)
ncc = 0.9 - 0.01*(ms - 1.3)**2 + rng.normal(0, 0.002, ms.size)
check("peak_from_scan = parabola_vertex", vir.parabola_vertex(ms, 1 - ncc),
      t_cal.peak_from_scan(ms, ncc))
check("peak_from_scan, k <= 0", vir.parabola_vertex(ms, ms**2*-1.0 + 1),
      t_cal.peak_from_scan(ms, ms**2))
X = np.column_stack([np.ones(200), np.linspace(0, 5, 200)])
yy = X @ (1.0, 0.4) + rng.normal(0, 0.1, 200)
yy[::17] += 5
w = rng.random(200) + 0.5
check("_robust_fit = huber_lstsq", vir.huber_lstsq(X, yy, w),
      t_sur._robust_fit(X, yy, w))
img7 = rng.random((101, 87))
check("bin_image = crop + rebin", vir.rebin(img7[:99, :87], (33, 29)),
      t_cal.bin_image(img7, 3))

print(f"{n_check} checks, {n_fail} failed")
sys.exit(1 if n_fail else 0)
