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
    src = (np.linspace(-2.0, 2.0, 5), np.linspace(-1.0, 1.0, 3))

    def fp(x):
        return np.stack([dd.dd_fp_line(np.rot90(x, -k, axes=(0, 1)), 9, 6,
                                       *src, 15.0, 27.0) for k in range(4)])

    def bp(s):
        return sum(np.rot90(dd.dd_bp_line(s[k], vol.shape, *src, 15.0, 27.0,
                                          norm=False), k, axes=(0, 1))
                   for k in range(4))

    sino = fp(vol)
    seen = []
    img = sirt.sirt(sino, fp, bp, vol.shape, n_iter=20, nonneg=True,
                    callback=lambda k, x: seen.append(k))
    assert seen == list(range(1, 21))
    assert img.min() >= 0
    assert np.linalg.norm(fp(img) - sino) < 0.1*np.linalg.norm(sino)
    with pytest.raises(ValueError, match="lam"):
        sirt.sirt(sino, fp, bp, vol.shape, lam=2.5)


def test_wls_reaches_weighted_least_squares():
    from vir.recon import wls
    rng = np.random.default_rng(3)
    A = rng.uniform(0, 1, (60, 20)).astype(np.float32)
    x = rng.uniform(0, 1, 20).astype(np.float32)
    w = rng.uniform(0.1, 5, 60).astype(np.float32)
    b = A @ x + rng.normal(size=60).astype(np.float32)/np.sqrt(w)
    ref = np.linalg.lstsq(A*np.sqrt(w)[:, None], b*np.sqrt(w), rcond=None)[0]
    misfit = []
    img = wls.wls(b, lambda v: A @ v, lambda s: A.T @ s, (20,), w,
                  n_iter=20000, callback=lambda k, x, m:
                  misfit.append(m) if k <= 50 else None)
    assert np.allclose(img, ref, atol=1e-4)
    assert np.all(np.diff(misfit) <= 1e-4*misfit[0])
    # mask keeps img0 outside, bounds clip
    mask = np.arange(20) < 10
    img = wls.wls(b, lambda v: A @ v, lambda s: A.T @ s, (20,), w,
                  n_iter=50, img0=np.full(20, 0.5), mask=mask,
                  bounds=(0.0, 0.8))
    assert np.all(img[10:] == 0.5) and img.min() >= 0 and img.max() <= 0.8
    sw = np.sqrt(w)
    img2 = wls.wls(b, lambda v: A @ v, lambda s: A.T @ s, (20,), n_iter=50,
                   sino_sw=sw, img0=np.full(20, 0.5), mask=mask,
                   bounds=(0.0, 0.8))
    assert np.allclose(img, img2)
    with pytest.raises(ValueError, match="lam"):
        wls.wls(b, lambda v: A @ v, lambda s: A.T @ s, (20,), w, lam=2.0)
    with pytest.raises(ValueError, match="one of"):
        wls.wls(b, lambda v: A @ v, lambda s: A.T @ s, (20,), w, sino_sw=sw)


def test_sirt_mask_bounds_prox_and_misfit():
    rng = np.random.default_rng(6)
    A = rng.uniform(0, 1, (40, 12))
    x = rng.uniform(0, 1, 12)
    b = A @ x
    mask = np.arange(12) < 8
    x0 = np.where(mask, 0.0, x)
    seen = []
    img = sirt.sirt(b, lambda v: A @ v, lambda s: A.T @ s, (12,), n_iter=3000,
                    img0=x0, mask=mask, bounds=(0.0, None),
                    callback=lambda k, im, m: seen.append(m))
    assert np.allclose(img, x, atol=1e-3)     # outside kept, inside solved
    assert seen[-1] < 1e-4*seen[0]
    # Restricting to the mask = SIRT on the masked columns only
    Am = A[:, mask]
    ref = sirt.sirt(b - A[:, ~mask] @ x[~mask], lambda v: Am @ v,
                    lambda s: Am.T @ s, (8,), n_iter=20)
    img = sirt.sirt(b, lambda v: A @ v, lambda s: A.T @ s, (12,), n_iter=20,
                    img0=x0, mask=mask)
    assert np.allclose(img[mask], ref, rtol=1e-5, atol=1e-6)
    pr = sirt.sirt(b, lambda v: A @ v, lambda s: A.T @ s, (12,), n_iter=5,
                   prox=lambda im: 0.5*im)
    assert np.all(np.isfinite(pr))


def test_poisson_linearize_weights_are_inverse_variances():
    from vir.recon import wls
    rng = np.random.default_rng(4)
    n0, dn0 = 50.0, -2.0
    n = rng.poisson(n0, 200000)
    resid, weight = wls.poisson_linearize(n, n0, dn0)
    assert resid.mean() == pytest.approx(0.0, abs=0.01)
    assert resid.var()*weight[0] == pytest.approx(1.0, rel=0.02)
    r, w = wls.poisson_linearize([3, 3], [0.0, 4.0], [-1.0, 0.0])
    assert np.all(r == 0) and np.all(w == 0)


def test_tv_prox_denoises_and_respects_mask():
    from vir.recon import tv
    rng = np.random.default_rng(5)
    img = np.zeros((30, 30, 12), np.float32)
    img[8:20, 10:22, 3:9] = -1.0
    noisy = img + rng.normal(0, 0.3, img.shape).astype(np.float32)
    u, p = tv.tv_prox(noisy, 0.2, n_iter=100)
    rms = lambda a: np.sqrt(np.mean(a**2))
    assert rms(u - img) < 0.3*rms(noisy - img)
    assert tv.tv_norm(u) < tv.tv_norm(noisy)
    u2, _ = tv.tv_prox(noisy, 0.2, n_iter=5, p=p)    # warm start continues
    assert np.abs(u2 - u).max() < 0.05
    # A step on the mask boundary is not penalised
    step = np.zeros((10, 10), np.float32)
    step[5:] = 1.0
    mask = np.zeros((10, 10), bool)
    mask[:5] = True
    assert tv.tv_norm(step, mask) == 0.0
    v, _ = tv.tv_prox(step, 0.5, mask=mask)
    assert np.allclose(v, step)


def test_wls_callback_takes_two_or_three_arguments():
    from vir.recon import wls
    rng = np.random.default_rng(7)
    A = rng.uniform(0, 1, (30, 10))
    b = A @ rng.uniform(0, 1, 10)
    two, three = [], []
    kw = dict(sino_w=np.ones(30), n_iter=4)
    wls.wls(b, lambda v: A @ v, lambda s: A.T @ s, (10,),
            callback=lambda k, im: two.append(k), **kw)
    wls.wls(b, lambda v: A @ v, lambda s: A.T @ s, (10,),
            callback=lambda k, im, m: three.append(m), **kw)
    assert two == [1, 2, 3, 4]
    assert len(three) == 4 and three[-1] < three[0]


def test_make_prox_warm_starts_and_resets():
    from vir.recon import tv
    rng = np.random.default_rng(8)
    img = np.zeros((20, 20), np.float32)
    img[5:15, 5:15] = 1.0
    noisy = img + rng.normal(0, 0.3, img.shape).astype(np.float32)
    prox = tv.make_prox(0.2, n_iter=10)
    for _ in range(10):                  # 10 warm-started calls of 10 ...
        u = prox(noisy)
    ref, _ = tv.tv_prox(noisy, 0.2, n_iter=100)  # ... = one call of 100
    assert np.allclose(u, ref, atol=1e-5)
    prox.reset()
    first, _ = tv.tv_prox(noisy, 0.2, n_iter=10)
    assert np.allclose(prox(noisy), first)
    assert prox(np.zeros((4, 4), np.float32)).shape == (4, 4)  # new shape
    # In a reconstruction
    A = rng.uniform(0, 1, (300, 16))
    x = sirt.sirt(A @ img[:4, :4].ravel(), lambda v: A @ v.ravel(),
                  lambda s: (A.T @ s).reshape(4, 4), (4, 4), n_iter=5,
                  prox=tv.make_prox(0.01))
    assert x.shape == (4, 4) and np.all(np.isfinite(x))
