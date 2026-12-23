"""Tests for vir.phantoms and vir.polyfit2d."""

import numpy as np
import pytest

import vir
from vir import phantoms


def test_voxelize_spheres_sums_values_and_volumes():
    spheres = [[2.0, -1.0, 0.5, 2.5, 1.0], [-3.0, 3.0, -1.0, 1.5, 2.0]]
    img = phantoms.voxelize_spheres(spheres, (24, 24, 16), 0.5)
    vol = 4/3*np.pi*(2.5**3 + 2*1.5**3)
    assert img.sum()*0.5**3 == pytest.approx(vol, rel=1e-3)
    one = phantoms.voxelize_sphere(spheres[0][:4], (24, 24, 16), 0.5)
    assert one.max() == 1.0


def test_voxelize_circle_area():
    img = phantoms.voxelize_circle((1.0, -2.0, 4.0), (30, 30), 0.5, rho=3.0)
    assert img.sum()*0.25 == pytest.approx(3.0*np.pi*16, rel=1e-4)


def test_phantom_class():
    ph = phantoms.Phantom([[1.0, -2.0, 0.5, 3.0, 1.0],
                           [-3.0, 2.0, -1.0, 2.0, 2.0]])
    lo, hi = ph.extent()
    assert np.allclose(lo, (-5, -5, -3)) and np.allclose(hi, (4, 4, 3.5))
    assert np.array_equal(ph.min_detector(0.7, pow2=False), (13, 10))
    assert np.array_equal(ph.min_detector(0.7), (16, 16))
    assert ph.voxelize((16, 16, 12)).shape == (16, 16, 12)
    assert phantoms.Phantom().n_s == 0
    with pytest.raises(ValueError, match="n_s, 5"):
        phantoms.Phantom([[1, 2, 3, 4]])


def test_polyfit2d_recovers_surface():
    x = np.linspace(-1, 1, 7)
    y = np.linspace(0, 2, 5)
    X, Y = np.meshgrid(x, y, indexing='ij')
    z = 1 + 2*X - 3*Y**2 + 0.5*X*Y
    coef = vir.polyfit2d(x, y, z, 1, 2)[0].reshape(2, 3)
    assert np.allclose(coef, [[1, 0, -3], [2, 0.5, 0]], atol=1e-10)
    coef = vir.polyfit2d(x, y, z, 2, 2, order=2)[0].reshape(3, 3)
    assert coef[2, 2] == 0 and coef[1, 2] == 0
