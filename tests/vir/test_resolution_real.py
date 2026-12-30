"""
Tests for the real-data (noisy) functions of vir.image.resolution and for
vir.image.masks.box_mask.
"""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from vir.image import resolution as res
from vir.image.masks import box_mask

RNG = np.random.default_rng(11)


def feature(shape, mu, sigma, amp=3.0, bg=0.4, d_vox=1.0):
    """Gaussian feature plus background on img[ix, iy(, iz)]."""
    d = np.broadcast_to(np.asarray(d_vox, float), (len(shape),))
    grid = np.meshgrid(*[np.arange(n)*dk for n, dk in zip(shape, d)],
                       indexing="ij")
    arg = sum((g - m)**2/(2*s**2) for g, m, s in zip(grid, mu, sigma))
    return amp*np.exp(-arg) + bg


def smooth_noise(shape, s, std):
    n = gaussian_filter(RNG.normal(size=shape), s)
    return n*std/n.std()


# ---- masks -----------------------------------------------------------------
def test_box_mask_2d_and_3d():
    m = box_mask((6, 5), (2, 3), 1)
    assert m.sum() == 9 and m[1:4, 2:5].all() and not m[0].any()
    m3 = box_mask((4, 4, 3), (1, 1, 1), (0, 1, 5))
    assert m3.sum() == 1*3*3
    with pytest.raises(ValueError):
        box_mask((4, 4), (1, 1, 1), 1)


# ---- finding the feature and measuring noise --------------------------------
def test_find_feature_ignores_border_and_single_pixels():
    img = feature((60, 50), (37.0, 21.0), (2.0, 2.0), bg=0.0)
    img += RNG.normal(0, 0.05, img.shape)
    img[2, 2] = 50.0                     # in the border
    img[20, 30] = 4.0                    # one hot pixel: smoothed away
    assert res.find_feature(img) == (37, 21)
    vol = np.repeat(img[:, :, None], 8, axis=2)
    assert res.find_feature(vol) == (37, 21)
    with pytest.raises(ValueError):
        res.find_feature(img, border=30)


def test_noise_std_leaves_feature_out_of_every_slice():
    vol = RNG.normal(0, 1, (40, 40, 10))
    vol[18:23, 18:23, :] += 100.0
    mask = box_mask((40, 40), (20, 20), 2)
    keep = np.broadcast_to(~mask[:, :, None], vol.shape)
    assert res.noise_std(vol, mask) == pytest.approx(vol[keep].std())
    assert res.noise_std(vol) > 10.0
    with pytest.raises(ValueError):
        res.noise_std(vol, np.ones((40, 40), bool))


def test_noise_region_stays_away_from_feature():
    img = np.zeros((100, 90, 7))
    reg = res.noise_region(img, (70, 20), size=35, keep_out=15)
    assert reg.shape == (35, 35, 7)
    assert np.shares_memory(reg, img)
    assert np.shares_memory(img[:35, 55:], reg)        # opposite corner
    reg = res.noise_region(np.zeros((60, 90)), (40, 20), size=35,
                           keep_out=15)
    assert reg.shape[0] == 40 - 15                     # stops short
    with pytest.warns(UserWarning):
        res.noise_region(np.zeros((40, 40)), (21, 20), keep_out=15)
    with pytest.raises(ValueError):
        res.noise_region(np.zeros((30, 30)), (15, 15), keep_out=15)


def test_acf_halfwidth_white_and_smoothed_noise():
    white = RNG.normal(size=(64, 64, 64))
    assert np.allclose(res.noise_acf_halfwidth(white), 0.5, atol=0.05)
    smooth = gaussian_filter(RNG.normal(size=(70, 70, 140)), (1.0, 1.0, 2.0))
    hw = res.noise_acf_halfwidth(smooth)
    # Gaussian-smoothed noise: 1.665 sigma, a little low (mean removal)
    assert np.allclose(hw, [1.665, 1.665, 3.33], rtol=0.1)
    hw_mean = res.noise_acf_halfwidth(smooth, detrend="mean")
    assert np.all(hw_mean >= hw - 1e-9)
    assert res.noise_acf_halfwidth(smooth, axis=2) == pytest.approx(hw[2])
    with pytest.raises(ValueError):
        res.noise_acf_halfwidth(smooth, detrend="poly")


def test_noise_cell_size():
    assert res.noise_cell_size([0.5, 0.5, 0.5]) == 1.0
    assert res.noise_cell_size([2.0, 2.0, 3.0]) == pytest.approx(96.0)
    assert res.noise_cell_size([0.1, 0.2]) == 1.0      # never below 1


# ---- the Gaussian fit -------------------------------------------------------
def test_feature_window_and_bounds():
    img = np.arange(40*30*6, dtype=float).reshape(40, 30, 6)
    w, start = res.feature_window(img, (20, 15), half=5)
    assert w.shape == (11, 11, 6) and start == (15, 10, 0)
    assert w[0, 0, 0] == img[15, 10, 0]
    w, start = res.feature_window(img, (20, 15), half=5, half_z=1)
    assert w.shape == (11, 11, 3) and start == (15, 10, 2)
    with pytest.raises(ValueError):
        res.feature_window(img, (3, 15), half=5)


@pytest.mark.parametrize("model", ["xy_z", "ortho"])
def test_fit_noiseless_3d_with_background(model):
    d_vox = (1.0, 1.0, 0.2)
    sx, sy = (2.0, 2.0) if model == "xy_z" else (1.8, 2.4)
    vol = feature((48, 44, 40), (23.4, 21.7, 4.1), (sx, sy, 1.1),
                  d_vox=d_vox)
    p, e, names = res.fit_feature_gaussian(vol, (23, 22), d_vox=d_vox,
                                           model=model)
    got = dict(zip(names, p))
    assert got["x0"] == pytest.approx(23.4, abs=1e-4)
    assert got["y0"] == pytest.approx(21.7, abs=1e-4)
    assert got["z0"] == pytest.approx(4.1, abs=1e-4)
    assert got["sigma_z"] == pytest.approx(1.1, rel=1e-4)
    assert got["bg"] == pytest.approx(0.4, abs=1e-5)
    if model == "xy_z":
        assert names == ("amp", "x0", "y0", "z0", "sigma_xy", "sigma_z",
                         "bg")
        assert got["sigma_xy"] == pytest.approx(2.0, rel=1e-4)
    else:
        assert got["sigma_x"] == pytest.approx(1.8, rel=1e-4)
        assert got["sigma_y"] == pytest.approx(2.4, rel=1e-4)


def test_fit_2d_and_errors_scale_with_cell():
    img = feature((50, 50), (24.6, 25.3), (2.2, 2.2))
    img += RNG.normal(0, 0.05, img.shape)
    p, e, names = res.fit_feature_gaussian(img, (25, 25))
    assert names == ("amp", "x0", "y0", "sigma_xy", "bg")
    assert p[3] == pytest.approx(2.2, abs=5*e[3])
    p4, e4, _ = res.fit_feature_gaussian(img, (25, 25), cell=4.0)
    assert np.allclose(p4, p) and np.allclose(e4, 2*e)
    with pytest.raises(ValueError):
        res.fit_feature_gaussian(img, (25, 25), model="rotated")
    with pytest.raises(ValueError):
        res.fit_feature_gaussian(np.ones(10), (5, 5))


def test_background_term_matters():
    from vir.image.psf import fit_gaussian_2d
    img = feature((41, 41), (20.0, 20.0), (2.0, 2.0), bg=0.5)
    x = np.arange(41.0)
    sig_psf = fit_gaussian_2d(x, x, img)[0][2]
    sig_res = res.fit_feature_gaussian(img, (20, 20))[0][3]
    assert sig_res == pytest.approx(2.0, rel=1e-4)
    assert sig_psf > 2.2                 # no background: too wide


def test_cell_scaling_gives_honest_errors():
    # Correlated noise: with errors scaled by sqrt(cell) about 95% of fits
    # land within 2 errors of the truth; unscaled, far fewer do
    n_trial, hits, hits_raw = 40, 0, 0
    for _ in range(n_trial):
        img = feature((80, 80), (40.0, 40.0), (2.5, 2.5), amp=1.0)
        img += smooth_noise(img.shape, 1.5, 0.08)
        c = res.find_feature(img)
        cell = res.noise_cell_size(res.noise_acf_halfwidth(
            res.noise_region(img, c, size=35, keep_out=12)))
        p, e, _ = res.fit_feature_gaussian(img, c, half=12, cell=cell)
        p_raw, e_raw, _ = res.fit_feature_gaussian(img, c, half=12)
        hits += abs(p[3] - 2.5) < 2*e[3]
        hits_raw += abs(p_raw[3] - 2.5) < 2*e_raw[3]
    assert hits/n_trial >= 0.85
    assert hits_raw < hits


def test_blur_difference():
    d2, e2 = res.blur_difference(2.0, 0.1, 2.5, 0.1)
    assert d2 == pytest.approx(2.25)
    assert e2 == pytest.approx(2*np.hypot(0.25, 0.2))
    d2, e2 = res.blur_difference([2.0, 3.0], [0.1, 0.1], [2.0, 3.0],
                                 [0.1, 0.1])
    assert np.allclose(d2, 0.0) and e2.shape == (2,)


# ---- whole-feature analysis, profiles and pairs ----------------------------
def _particle(sigma, mu=(30.4, 28.7, 14.2), seed=0, shape=(60, 60, 40),
              d_vox=(1.0, 1.0, 0.5)):
    rng = np.random.default_rng(seed)
    return (feature(shape, mu, sigma, amp=40.0, bg=100.0, d_vox=d_vox)
            + rng.normal(0, 1.0, shape))


def test_analyse_feature_recovers_widths():
    d = (1.0, 1.0, 0.5)
    fit = res.analyse_feature(_particle((1.8, 1.8, 2.2)), d_vox=d)
    assert res.fit_width_keys(fit) == ("xy", "z")
    assert abs(fit["sigma_xy"] - 1.8) < 3*fit["err_sigma_xy"] + 0.02
    assert abs(fit["sigma_z"] - 2.2) < 3*fit["err_sigma_z"] + 0.02
    assert (fit["cx"], fit["cy"]) == (30, 29)
    assert fit["cnr"] == pytest.approx(40.0, rel=0.1)
    assert len(fit["acf_halfwidth"]) == 3 and fit["cell"] >= 1
    ortho = res.analyse_feature(_particle((1.8, 1.8, 2.2)), (30, 29), d,
                                model="ortho")
    assert res.fit_width_keys(ortho) == ("x", "y", "z")


def test_feature_profile_matches_model_without_noise():
    d = (1.0, 1.0, 0.5)
    img = feature((60, 60, 40), (30.4, 28.7, 14.2), (1.8, 1.8, 2.2),
                  amp=40.0, bg=100.0, d_vox=d)
    fit = res.analyse_feature(img + 1e-3*RNG.standard_normal(img.shape),
                              d_vox=d)
    for axis in (0, 1, 2):
        pos, prof, pos_m, model = res.feature_profile(img, fit, axis,
                                                      d_vox=d)
        assert pos.shape == prof.shape and pos_m.shape == model.shape
        assert np.allclose(np.interp(pos, pos_m, model), prof, atol=0.05)
        assert abs(pos_m[np.argmax(model)]) < 0.05     # aligned on centre


def test_blur_pairs_sign_and_count():
    d = (1.0, 1.0, 0.5)
    fits = [res.analyse_feature(_particle(s, seed=k), d_vox=d)
            for k, s in enumerate(((1.6, 1.6, 2.0), (2.3, 2.3, 2.0),
                                   (1.6, 1.6, 2.0)))]
    pairs = res.blur_pairs(fits, ["a", "b", "c"])
    assert len(pairs) == 3*2                         # 3 pairs x (xy, z)
    ab = next(p for p in pairs if (p["a"], p["b"], p["axis"])
              == ("a", "b", "xy"))
    assert ab["d_sigma2"] > 0 and ab["significant"]
    ac = next(p for p in pairs if (p["a"], p["b"], p["axis"])
              == ("a", "c", "xy"))
    assert not ac["significant"]
    assert res.blur_pairs(fits[:2])[0]["a"] == "0"
