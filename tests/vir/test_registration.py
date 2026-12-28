"""Tests for vir.image.registration: known shifts are recovered."""

import numpy as np
import pytest
from scipy import ndimage as ndi

from vir.image import registration as reg

RNG = np.random.default_rng(3)


def _texture(shape=(96, 112), sigma=2.0):
    """Smooth random image with structure on several scales."""
    return ndi.gaussian_filter(RNG.standard_normal(shape), sigma)


def test_bandpass_removes_constant_and_slow_gradient():
    x = np.add.outer(np.arange(128.0), np.zeros(128)) + 5.0
    assert np.abs(reg.bandpass(x, 1.0, 8.0)[40:-40, 40:-40]).max() < 1e-6


@pytest.mark.parametrize("s", [(3.0, -5.0), (-2.4, 1.7)])
def test_phase_correlation_finds_the_shift(s):
    a = _texture()
    b = ndi.shift(a, s, order=3, mode='wrap')
    assert np.allclose(reg.phase_correlation(a, b), s, atol=0.3)


def test_patch_shift_sign_and_limit():
    a = _texture((64, 64))
    b = ndi.shift(a, (2.0, -3.0), order=3, mode='nearest')
    s = reg.patch_shift(a, b, max_shift=8)
    assert np.allclose(s, (2.0, -3.0), atol=0.5)      # biased towards 0
    assert reg.patch_shift(a, b, max_shift=2) is None


def test_refined_shift_removes_the_bias():
    a = _texture((128, 128))
    s_true = (1.37, -2.61)
    b = ndi.shift(a, s_true, order=3, mode='nearest')
    s = reg.refined_shift(a, b, 32, 40, 48, max_shift=6)
    assert np.allclose(s, s_true, atol=0.02)
    s2 = reg.refined_shift(a, b, 32, 40, (40, 56), max_shift=6)
    assert np.allclose(s2, s_true, atol=0.02)
    a_nan = a.copy()
    a_nan[50, 50] = np.nan
    assert reg.refined_shift(a_nan, b, 32, 40, 48, max_shift=6) is None


def test_masked_ncc_ignores_masked_pixels():
    a = _texture((48, 48))
    b = np.roll(a, (3, -4), axis=(0, 1))
    mask = np.ones_like(a, dtype=bool)
    mask[:, :6] = mask[:, -6:] = False            # wrapped columns
    mask[:6] = mask[-6:] = False
    b_bad = np.where(mask, b, 1e3)                # garbage where masked
    ncc, n = reg.masked_ncc(a, mask, b_bad, mask)
    k = np.unravel_index(np.argmax(ncc), ncc.shape)
    shift = [ki - 2*ni if ki > ni else ki for ki, ni in zip(k, a.shape)]
    assert shift == [3, -4] and ncc[k] > 0.99
    assert ncc.shape == n.shape == (96, 96)


def test_profile_shift():
    v = np.arange(200.0)
    pa = np.sin(v/7.0) + 0.5*np.sin(v/3.1)
    pb = np.sin((v - 2.3)/7.0) + 0.5*np.sin((v - 2.3)/3.1)
    s, ncc = reg.profile_shift(pa, pb, 0.0, 6.0)
    assert abs(s - 2.3) < 0.01 and ncc > 0.999
    assert reg.profile_shift(pa[:20], pb[:20], 0.0, 6.0)[0] is None
