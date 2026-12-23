"""Tests for vir.recon: filters, FBP and FDK against analytic phantoms,
and SIRT against a small explicit system matrix."""

import numpy as np
import pytest

from vir import phantoms
from vir.proj import analytic_sino as asn
from vir.proj import dd, pf
from vir.recon import fbp, filtration, sirt

C = (3.0, -5.0, 8.0)
N, D_PIX = 64, 0.5


def _inside_outside(img, C, shape, d_pix):
    """Return the mean inside (r - 1) and mean |value| outside (r + 2) a
    circle, away from the edge ringing."""
    x0, y0, r = C
    inner = phantoms.voxelize_circle((x0, y0, r - 1), shape, d_pix) == 1
    outer = phantoms.voxelize_circle((x0, y0, r + 2), shape, d_pix) == 0
    x = (np.arange(shape[0]) - (shape[0] - 1)/2)*d_pix
    in_fov = np.hypot(x[:, None], x[None, :]) < 0.4*shape[0]*d_pix
    return img[inner].mean(), np.abs(img[outer & in_fov]).mean()


# ---- filters ----------------------------------------------------------------
def test_ramp_real_space_close_to_abs_f():
    H, f = filtration.ramp_filter(64, du=0.5, return_freq=True)
    H_f = filtration.ramp_filter(64, du=0.5, real_space=False)
    mid = (f > 0.1) & (f < 0.8)
    assert np.allclose(H[mid], H_f[mid], rtol=0.02)
    assert np.all(H[f > 1.0] == 0)              # Nyquist cutoff at 1/(2 du)


def test_windows_and_errors():
    H, f = filtration.ramp_filter(32, return_freq=True)
    for w in ("hann", "hamming", "blackman", "cosine"):
        H_w = filtration.window_filter(H, f, filter_type=w)
        assert np.all(H_w <= H + 1e-12)
        at_cutoff = 0.08*H[-1] if w == "hamming" else 0.0
        assert H_w[-1] == pytest.approx(at_cutoff, abs=1e-12)
    H_sl = filtration.window_filter(H, f, filter_type="shepp-logan")
    assert H_sl[-1] == pytest.approx(H[-1]*2/np.pi)
    with pytest.raises(ValueError, match="filter_type"):
        filtration.window_filter(H, f, filter_type="hanning")
    with pytest.raises(ValueError, match="real_space"):
        filtration.ramp_filter(32, curved=True, real_space=False)
    sino = np.ones((3, 8))
    out = filtration.filter_sino(sino, filter_type=None)
    assert np.array_equal(out, sino) and out is not sino


# ---- FBP and FDK ------------------------------------------------------------
@pytest.mark.parametrize("coverage", [np.pi, 2*np.pi])
def test_fbp_par_2d(coverage):
    ang = np.linspace(0, coverage, 180, endpoint=False)
    u_arr = pf.det_censpace(129, 0.4, 0.3)
    sino = asn.circle_sino_par_2d(C, ang, u_arr, 0.4, n_sub=4)
    img = fbp.fbp_par_2d(sino, ang, (N, N), 0.4, 0.3, D_PIX)
    inside, outside = _inside_outside(img, C, (N, N), D_PIX)
    assert inside == pytest.approx(1.0, abs=2e-3)
    assert outside < 0.02


def test_fbp_fan_2d_flat_and_curved():
    ang = np.linspace(0, 2*np.pi, 240, endpoint=False)
    DSO, DSD, du, su = 40.0, 70.0, 0.6, 0.25
    u_arr = pf.det_censpace(129, du, su)
    sino = asn.circle_sino_fan_2d(C, ang, u_arr, DSO, DSD, du, n_sub=4)
    img = fbp.fbp_fan_2d(sino, ang, (N, N), DSO, DSD, du, su, D_PIX)
    inside, outside = _inside_outside(img, C, (N, N), D_PIX)
    assert inside == pytest.approx(1.0, abs=2e-3) and outside < 0.02

    gamma_arr = u_arr/DSD                     # curved: equal angles
    sino = asn.circle_sino_fan_2d(C, ang, DSD*np.tan(gamma_arr), DSO, DSD)
    img = fbp.fbp_fan_2d(sino, ang, (N, N), DSO, DSD, du, su, D_PIX,
                         curved=True)
    inside, outside = _inside_outside(img, C, (N, N), D_PIX)
    assert inside == pytest.approx(1.0, abs=2e-3) and outside < 0.02


def test_fan_short_scan_warns():
    ang = np.linspace(0, np.pi, 60, endpoint=False)
    with pytest.warns(UserWarning, match="short-scan"):
        fbp.fbp_fan_2d(np.zeros((60, 32)), ang, (8, 8), 40.0, 70.0)


def test_fdk_cone_3d_mid_plane():
    S = (2.0, -3.0, 0.0, 6.0)
    DSO, DSD, du = 60.0, 100.0, 0.8
    ang = np.linspace(0, 2*np.pi, 120, endpoint=False)
    u_arr = pf.det_censpace(65, du, 0.2)
    v_arr = pf.det_censpace(9, du, 0.0)
    sino = asn.sphere_sino_cone_3d(S, ang, u_arr, v_arr, DSO, DSD, du, du,
                                   n_sub=3)
    vol = fbp.fdk_cone_3d(sino, ang, (48, 48, 3), DSO, DSD, du, du, 0.2,
                          0.0, 0.5)
    inside, outside = _inside_outside(vol[:, :, 1], (2.0, -3.0, 6.0),
                                      (48, 48), 0.5)
    assert inside == pytest.approx(1.0, abs=5e-3) and outside < 0.02


# ---- SIRT -------------------------------------------------------------------
def test_sirt_matches_formula_on_matrix():
    rng = np.random.default_rng(3)
    A = rng.random((12, 6))*(rng.random((12, 6)) > 0.3)
    x_true = rng.random(6)
    b = A @ x_true
    b[4] = np.nan                                       # unmeasured bin

    def fp(x):
        return A @ x

    def bp(y):
        return A.T @ y

    img = sirt.sirt(b, fp, bp, (6,), n_iter=7, lam=0.8)

    W = np.isfinite(b).astype(float)
    bb = np.where(W > 0, b, 0)
    R = W/np.where(A.sum(1) > 0, A.sum(1), np.inf)
    col = A.T @ W
    Cw = np.where(col > 0, 1/np.where(col > 0, col, 1), 0)
    x = np.zeros(6)
    for _ in range(7):
        x = x + 0.8*Cw*(A.T @ (R*(bb - A @ x)))
    assert np.allclose(img, x, rtol=1e-5, atol=1e-6)


def test_sirt_converges_and_checks_inputs():
    vol = np.zeros((6, 6, 4), np.float32)
    vol[2:4, 1:5, 1:3] = 1.0
    args = (9, 6, 5, 3, 15.0, 27.0)

    def fp(x):
        return dd.dd_fp_square(x, *args)

    def bp(s):
        return dd.dd_bp_square(s, vol.shape, 15.0, 27.0, norm=False)

    sino = fp(vol)
    seen = []
    img = sirt.sirt(sino, fp, bp, vol.shape, n_iter=20, nonneg=True,
                    callback=lambda k, x: seen.append(k))
    assert seen == list(range(1, 21))
    assert img.min() >= 0
    assert np.linalg.norm(fp(img) - sino) < 0.1*np.linalg.norm(sino)
    with pytest.raises(ValueError, match="lam"):
        sirt.sirt(sino, fp, bp, vol.shape, lam=2.5)
