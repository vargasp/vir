"""Tests for vir.core and vir.coords."""

import numpy as np
import pytest

import vir
from vir import coords


def test_as_vector_repeats_and_checks_length():
    assert np.array_equal(vir.as_vector(2, 3), [2.0, 2.0, 2.0])
    assert np.array_equal(vir.as_vector([1, 2, 3], 3, dtype=int), [1, 2, 3])
    with pytest.raises(ValueError):
        vir.as_vector([1, 2], 3)


def test_rebin_averages_blocks():
    a = np.arange(16.0).reshape(4, 4)
    b = vir.rebin(a, 2)
    assert b.shape == (2, 2)
    assert b[0, 0] == pytest.approx(np.mean([0, 1, 4, 5]))
    with pytest.raises(ValueError):
        vir.rebin(a, 3)


def test_censpace_boundspace_are_centred_and_consistent():
    x_arr = vir.censpace(5, 0.5, 2.0)
    x_bnd_arr = vir.boundspace(5, 0.5, 2.0)
    assert x_arr.mean() == pytest.approx(2.0)
    assert np.allclose(np.diff(x_arr), 0.5)
    assert np.allclose(0.5*(x_bnd_arr[:-1] + x_bnd_arr[1:]), x_arr)


def test_sample_circle_and_sphere_lie_on_radius():
    x, y = vir.sample_circle(2.0, 32)
    assert np.allclose(np.hypot(x, y), 2.0)
    x, y, z = vir.sample_sphere(3.0, 100)
    assert np.allclose(np.sqrt(x**2 + y**2 + z**2), 3.0)


def test_coordinate_round_trips():
    rng = np.random.default_rng(1)
    x, y, z = rng.normal(size=(3, 50))
    assert np.allclose(coords.pol_to_cart(*coords.cart_to_pol(x, y)), (x, y))
    assert np.allclose(coords.sph_to_cart(*coords.cart_to_sph(x, y, z)),
                       (x, y, z))
    r, az, el = coords.cart_to_sph(0.0, 0.0, 2.0)
    assert (r, el) == pytest.approx((2.0, np.pi/2))


def test_calling_convention_after_plain_import():
    import subprocess
    import sys

    code = ("import sys, vir; "
            "assert 'scipy' not in sys.modules; "
            "vir.analytic_geom.points_from_grid([0], [0], [0]); "
            "vir.acq.Scan(na=4); vir.image.masks.circle_mask((4, 4)); "
            "vir.affine.translation_matrix((1, 2)); vir.rebin([1.0, 2.0], 1)")
    subprocess.run([sys.executable, "-c", code], check=True,
                   env={"PYTHONPATH": str(__import__("pathlib").Path(
                       vir.__file__).parents[1])})
