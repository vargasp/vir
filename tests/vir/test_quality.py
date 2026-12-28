"""Tests for vir.image.quality, vir.sino.stripes, the new vir.core fits,
outlier masks and opposed_center."""

import numpy as np
import pytest
from scipy import ndimage as ndi

import vir
from vir.image import masks, quality
from vir.proj import analytic_sino as asn
from vir.sino import rotation as rot
from vir.sino import stripes

RNG = np.random.default_rng(5)


def _phantom(n=128):
    img = np.zeros((n, n))
    ix, iy = np.mgrid[0:n, 0:n] - (n - 1)/2
    img[ix**2 + iy**2 < (0.35*n)**2] = 1.0
    img[(ix - 10)**2 + (iy + 15)**2 < 64] = 2.0
    return img


# ---- slice quality ---------------------------------------------------------
def test_sharpness_drops_with_blur():
    img = _phantom()
    assert quality.sharpness(img) > 1.5*quality.sharpness(
        ndi.gaussian_filter(img, 3.0))


def test_negativity_and_entropy():
    img = _phantom()
    assert quality.negativity(img) == 0.0
    noisy = img + RNG.normal(0, 0.3, img.shape)
    assert 0 < quality.negativity(noisy) < 0.5
    assert quality.histogram_entropy(noisy) > quality.histogram_entropy(img)


def test_ring_level_finds_an_added_ring():
    n = 128
    img = _phantom(n)
    ix, iy = np.mgrid[0:n, 0:n] - (n - 1)/2
    ring = 0.2*(np.abs(np.hypot(ix, iy) - 30) < 1)
    base, _ = quality.ring_level(img)
    level, prof = quality.ring_level(img + ring)
    assert level > 3*base and prof.shape == (n//2,)
    assert np.argmax(prof) in (29, 30, 31)


# ---- sinogram stripes ------------------------------------------------------
def test_noise_sigma_and_stripe_level():
    na, nu = 400, 200
    sino = RNG.normal(0, 0.05, (na, nu))
    assert abs(stripes.noise_sigma(sino) - 0.05) < 0.003
    lvl = stripes.stripe_level(sino, stripes.noise_sigma(sino))
    assert 0.6 < lvl < 1.5                        # noise only
    prof = stripes.stripe_profile(sino + 0.3*(np.arange(nu) == 80))
    assert prof.shape == (nu,) and np.argmax(prof) == 80
    sino += RNG.normal(0, 0.01, nu)               # a stripe in every column
    assert stripes.stripe_level(sino, stripes.noise_sigma(sino)) > 2*lvl


def test_stripes_3d_layout():
    sino = RNG.normal(0, 0.05, (50, 4, 60))
    sino[:, 2, 30] += 1.0
    prof = stripes.stripe_profile(sino)
    assert prof.shape == (4, 60)
    assert np.unravel_index(np.argmax(prof), prof.shape) == (2, 30)


# ---- core fits -------------------------------------------------------------
def test_robust_std():
    x = RNG.normal(0, 2.0, 20000)
    x[:500] = 1e6
    assert abs(vir.robust_std(x) - 2.0) < 0.1


def test_huber_lstsq_resists_outliers():
    x = np.linspace(0, 10, 200)
    y = 1.5 + 0.7*x + RNG.normal(0, 0.1, x.size)
    y[::20] += 30.0                               # 5 % outliers
    X = np.column_stack([np.ones_like(x), x])
    coef, r, sig, cov = vir.huber_lstsq(X, y)
    assert np.allclose(coef, (1.5, 0.7), atol=0.05)
    assert 0.07 < sig < 0.15 and cov.shape == (2, 2)
    assert r.shape == y.shape


def test_parabola_vertex_and_fit_vee():
    x = np.linspace(-3, 3, 25)
    x0, err, k = vir.parabola_vertex(x, 2.0 + 0.5*(x - 0.8)**2)
    assert abs(x0 - 0.8) < 1e-9 and k > 0 and err < 1e-6
    assert np.isnan(vir.parabola_vertex(x, -x**2)[1])
    y = 1.0 + 2.0*np.sqrt((x + 0.6)**2 + 0.3**2)
    e, e_err = vir.fit_vee(x, y)
    assert abs(e + 0.6) < 1e-3 and e_err >= 0.01
    assert vir.fit_vee(x, -y, minimum=False)[0] == pytest.approx(e, abs=1e-3)
    assert vir.fit_vee(x, x) == (None, None)      # minimum at the edge


# ---- outlier masks ---------------------------------------------------------
def test_outlier_mask_and_fill():
    flat = 1000.0 + RNG.normal(0, 5, (64, 64))
    flat[10, 20] = 2000.0
    flat[40, 7] = 100.0
    mask = masks.outlier_mask(flat)
    assert mask.sum() == 2 and mask[10, 20] and mask[40, 7]
    fixed = masks.fill_masked(flat, mask)
    assert abs(fixed[10, 20] - 1000) < 30 and fixed[0, 0] == flat[0, 0]


# ---- opposed views ---------------------------------------------------------
@pytest.mark.parametrize("cov", [np.pi, 2*np.pi])
def test_opposed_center_recovers_the_detector_shift(cov):
    nu, su = 201, 3.4
    ang = np.linspace(0, cov, 360, endpoint=False)
    u = vir.censpace(nu, 1.0, su)
    sino = sum(asn.circle_sino_par_2d(C, ang, u) for C in
               ((20.0, -10.0, 15.0), (-30.0, 25.0, 6.0), (5.0, 40.0, 4.0)))
    center, ncc, n_pairs = rot.opposed_center(sino, ang)
    # su shifts the detector, so the axis is at (nu - 1)/2 - su
    assert abs(center - ((nu - 1)/2 - su)) < 0.15
    assert ncc > 0.9
    assert n_pairs == (1 if cov < 4 else 90)     # 180 pairs, every 2nd
    assert rot.opposed_center(sino[:100], ang[:100])[0] is None
