"""Tests for vir.acq and vir.image.masks."""

import warnings

import numpy as np
import pytest

from vir.acq import Detector, Grid, Scan, ray_ends_circular, ray_ends_square
from vir.image.masks import circle_mask, mask_outside_circle


def test_grid_centred_with_edges():
    g = Grid((4, 6), d=(1.0, 0.5), c=(0.0, 2.0))
    assert (g.nx, g.ny, g.ndim, g.d_pix) == (4, 6, 2, None)
    assert g.y_arr.mean() == pytest.approx(2.0)
    assert g.x_bnd_arr.size == 5
    assert Grid(8).shape == (8, 8, 8) and Grid(8).d_pix == 1.0


def test_detector_lets_average_to_bin_centres():
    det = Detector(nu=8, du=2.0, su=0.25, nv=4, nu_lets=3, nv_lets=2)
    assert det.ndim == 2 and det.dv == 2.0
    assert np.allclose(det.u_lets_arr.mean(axis=1), det.u_arr)
    assert det.u_arr.mean() == pytest.approx(0.25*2.0)
    assert Detector(nu=8).nv is None


def test_scan_circular_and_helical():
    s = Scan(na=360)
    assert s.na_rot == 360 and s.kind == "par" and np.all(s.z_arr == 0)
    h = Scan(na=200, coverage=4*np.pi, pitch=1.0, collimation=10.0)
    assert h.dz*h.na_rot == pytest.approx(10.0)     # travel per rotation
    assert h.z_arr.mean() == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError):
        Scan(fan_angle=0.5)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        Scan(na=7, coverage=1.0)
    assert len(w) == 1


def test_update_angles_uses_its_arguments():
    s = Scan(na=96, coverage=6*np.pi, pitch=0.5, collimation=16)
    s.update_angles(list(np.linspace(0, 4*np.pi, 100, endpoint=False)),
                    d_ang=2*np.pi/50, coverage=4*np.pi)
    assert s.na == 100 and s.na_rot == 50
    assert s.dz == pytest.approx(0.5*16*2/100)


def test_interp_z_rows_bracket_the_slice():
    s = Scan(na=96, coverage=6*np.pi, pitch=0.5, collimation=16)
    v_arr = np.arange(16) - 7.5
    z_int = np.array([-3.2, 0.0, 1.7])
    out = s.interp_z(z_int, s.ang_arr[5], v_arr)
    dz_next = out[3]
    assert np.all(dz_next[:, 0] <= 0) and np.all(dz_next[:, 1] >= 0)
    assert np.allclose(out[1], 0.0)          # ang is an acquired view


def test_fan_rays_follow_proj_gantry():
    ang_arr = np.array([0.0, np.pi/2])
    u_arr = np.array([-1.0, 0.0, 1.0])
    pt_src, pt_trg = ray_ends_circular(u_arr, ang_arr, "fan", DSO=50.0,
                                       DSD=80.0)
    assert pt_src.shape == (2, 3, 3)
    assert np.allclose(pt_src[0, 1], [50.0, 0.0, 0.0])
    assert np.allclose(pt_trg[0, 1], [-30.0, 0.0, 0.0])
    assert np.allclose(pt_trg[1, 2], [-1.0, -30.0, 0.0])   # u axis (-sin, cos)


def test_parallel_rays_run_along_cos_sin():
    ang = 0.7
    pt_src, pt_trg = ray_ends_circular(np.linspace(-2, 2, 5), [ang], "par")
    r_vec = pt_trg - pt_src
    r_hat = r_vec/np.linalg.norm(r_vec, axis=-1, keepdims=True)
    assert np.allclose(r_hat[..., :2], [np.cos(ang), np.sin(ang)])


def test_cone_requires_v_arr():
    with pytest.raises(ValueError):
        ray_ends_circular([0.0], [0.0], "cone", DSO=1.0, DSD=2.0)


def test_cone_rays_in_sinogram_order():
    u_arr, v_arr = np.linspace(-2, 2, 5), np.linspace(-1, 1, 3)
    _, pt_trg = ray_ends_circular(u_arr, [0.0, 1.0], "cone", DSO=50.0,
                                  DSD=80.0, v_arr=v_arr)
    assert pt_trg.shape == (2, 3, 5, 3)                 # (na, nv, nu, 3)
    assert np.allclose(pt_trg[0, :, 0, 2], v_arr)       # rows are z
    assert np.allclose(pt_trg[0, 0, :, 1], u_arr)       # u is +y at 0
    with pytest.raises(ValueError, match="1-D"):
        ray_ends_circular(np.zeros((5, 2)), [0.0], "cone", DSO=50.0,
                          DSD=80.0, v_arr=v_arr)


def test_square_ring_shapes_and_sides():
    pt_src, pt_trg = ray_ends_square(np.linspace(-1, 1, 5), 3.0,
                                     np.linspace(0.2, 1.2, 4))
    assert pt_src.shape == pt_trg.shape == (5, 4, 4, 3)
    assert np.allclose(pt_src[:, :, 0, 1], -3.0)
    assert np.allclose(np.linalg.norm(pt_trg - pt_src, axis=-1), 15.0)


def test_masks_symmetric_and_filled():
    m = circle_mask((10, 10))
    assert np.array_equal(m, m[::-1]) and np.array_equal(m, m.T)
    out = mask_outside_circle(np.ones((9, 9)), r=3, fill=-1)
    assert out[4, 4] == 1 and out[0, 0] == -1
