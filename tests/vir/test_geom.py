"""Tests for vir.analytic_geom and vir.affine."""

import numpy as np
import pytest

from vir import affine
from vir import analytic_geom as ag

RNG = np.random.default_rng(2)


# ---- points, lines, planes -------------------------------------------------
def test_plane_from_points_contains_points_and_is_normalised():
    pt0, pt1, pt2 = RNG.normal(size=(3, 6, 3))
    P = ag.plane_from_points(pt0, pt1, pt2)
    assert np.allclose(np.linalg.norm(P[..., :3], axis=-1), 1.0)
    for pt in (pt0, pt1, pt2):
        assert np.allclose(ag.point_plane_dist(pt, P), 0.0)


def test_plane_form_round_trip():
    Pg = RNG.normal(size=(5, 4))
    P = ag.plane_normalize(Pg)
    Pn = ag.plane_to_point_normal(Pg)
    assert np.allclose(ag.plane_from_point_normal(Pn), P)


def test_line_plane_inter_lies_on_both():
    L = RNG.normal(size=(7, 2, 3))
    P = ag.plane_normalize(RNG.normal(size=4))
    pt = ag.line_plane_inter(L, P)
    assert np.allclose(ag.point_plane_dist(pt, P), 0.0)
    assert np.allclose(ag.line_point_dist(L, pt), 0.0, atol=1e-9)


def test_line_plane_inter_parallel_and_in_plane():
    P = np.array([0.0, 0.0, 1.0, 0.0])
    L = np.array([[[0, 0, 1], [1, 0, 0]], [[0, 0, 0], [1, 0, 0]]], float)
    pt = ag.line_plane_inter(L, P)
    assert np.all(np.isnan(pt[0])) and np.all(np.isinf(pt[1]))


def test_broadcasting_lines_against_planes():
    L = RNG.normal(size=(4, 1, 2, 3))
    P = ag.plane_normalize(RNG.normal(size=(1, 5, 4)))
    assert ag.line_plane_inter(L, P).shape == (4, 5, 3)


# ---- spheres ----------------------------------------------------------
def test_line_sphere_inter_points_on_sphere():
    S = np.array([0.5, -0.2, 0.1, 2.0])
    L = ag.line_from_points([-5.0, 0.0, 0.0], [5.0, 0.1, 0.2])
    pt_pair = ag.line_sphere_inter(L, S)
    assert np.allclose(np.linalg.norm(pt_pair - S[:3], axis=-1), 2.0)


def test_plane_sphere_inter_radius_by_pythagoras():
    S = np.array([0.0, 0.0, 1.0, 2.0])
    P = np.array([0.0, 0.0, 1.0, 2.5])          # plane z = 2.5
    C = ag.plane_sphere_inter(P, S)
    assert np.allclose(C, [0.0, 0.0, 2.5, np.sqrt(4.0 - 1.5**2)])
    assert ag.plane_sphere_inter_radius(P, S) == pytest.approx(C[3])
    assert ag.plane_sphere_dist(P, S) == pytest.approx(-1.5)
    assert ag.plane_sphere_inter_radius([0, 0, 1, 9.0], S) == 0.0


# ---- polygons, solid angles, etendue ----------------------------------
SQUARE = np.array([[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)


def test_polygon_area_and_center():
    assert ag.polygon_area(SQUARE) == pytest.approx(4.0)
    assert np.allclose(ag.polygon_center(SQUARE), [0, 0, 1])


def test_cube_face_is_one_sixth_of_the_sphere():
    omega = ag.polygon_solid_angle(SQUARE)
    assert omega == pytest.approx(4*np.pi/6)
    assert omega == pytest.approx(ag.polygon_solid_angle(SQUARE[::-1]))
    assert ag.rect_solid_angle(-1, 1, -1, 1, 1.0) == pytest.approx(omega)
    assert ag.pyramid_solid_angle([0, 0, 0], SQUARE) == pytest.approx(omega)
    theta1, theta2 = ag.pyramid_apex_angles([0, 0, 0], SQUARE)
    assert ag.rect_pyramid_solid_angle(theta1, theta2) == pytest.approx(omega)


def test_cone_solid_angle_hemisphere():
    assert ag.cone_solid_angle(np.pi/2) == pytest.approx(2*np.pi)


def test_large_rectangle_projected_solid_angle_tends_to_pi():
    assert ag.rect_projected_solid_angle(-1e4, 1e4, -1e4, 1e4, 1.0) == \
        pytest.approx(np.pi, rel=1e-3)


def test_etendue_of_small_elements_matches_far_field():
    z = 1000.0
    T = ag.rect_rect_etendue(0, 1, 0, 1, 0, 1, 0, 1, z)
    assert T == pytest.approx(1.0/z**2, rel=1e-5)


def test_pyramid_effective_area_of_facing_square():
    assert ag.pyramid_effective_area([0, 0, 0], SQUARE) == pytest.approx(4.0)


# ---- affine -----------------------------------------------------------
def test_rotation_about_centre_keeps_centre_fixed():
    pt_c = np.array([5.0, 6.0, 7.0])
    R = affine.rotation_matrix((0.1, 0.2, 0.3), pt_c=pt_c)
    assert R.shape == (4, 4)
    assert np.allclose(R @ np.append(pt_c, 1.0), np.append(pt_c, 1.0),
                       atol=1e-5)


def test_full_turn_is_identity():
    assert np.allclose(affine.rotation_matrix(2*np.pi), np.identity(3),
                       atol=1e-6)


def test_scale_keeps_centre_fixed():
    S = affine.scale_matrix((2.0, 0.5), pt_c=(3.0, 4.0))
    assert np.allclose(S @ [3.0, 4.0, 1.0], [3.0, 4.0, 1.0])


@pytest.mark.parametrize("shape", [(7,), (5, 6), (4, 5, 6)])
def test_index_coords_shapes(shape):
    coords = affine.index_coords(shape, homogeneous=True)
    assert coords.shape == shape[:-1] + (len(shape) + 1, shape[-1])
    with pytest.raises(ValueError):
        affine.index_coords((2, 2, 2, 2))


def test_resample_identity_returns_array():
    img = RNG.random((6, 7, 8))
    out = affine.resample(img, affine.index_coords(img.shape, True))
    assert np.allclose(out, img)
