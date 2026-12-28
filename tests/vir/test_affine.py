"""
Tests for vir.affine: affine matrices, index coordinates, resampling and
homographies.

Coordinates are array index order (i0, i1, i2). A rank-(k + 1) matrix acts
on homogeneous column vectors (i0, ..., 1).
"""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from vir import affine


# ---- translation -----------------------------------------------------------
def test_translation_matrix():
    T = affine.translation_matrix((2.0, -3.0, 4.0))
    assert T.shape == (4, 4)
    assert np.allclose(T @ [1.0, 2.0, 3.0, 1.0], [3.0, -1.0, 7.0, 1.0])


def test_translation_rank_padding_and_inverse():
    T = affine.translation_matrix((1.0, 2.0), rank=4)
    assert T.shape == (4, 4)
    assert np.allclose(T @ [0.0, 0.0, 5.0, 1.0], [1.0, 2.0, 5.0, 1.0])
    T_inv = affine.translation_matrix((-1.0, -2.0), rank=4)
    assert np.allclose(T @ T_inv, np.identity(4))


# ---- rotation --------------------------------------------------------------
def test_rotation_90_degrees():
    R = affine.rotation_matrix(np.pi/2)
    assert np.allclose(R @ [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], atol=1e-6)


def test_rotation_single_angle_is_about_last_axis():
    # one angle rotates (i0, i1) about axis 2, leaving i2 alone
    R = affine.rotation_matrix((0.0, 0.0, np.pi/2), pt_c=(0.0, 0.0, 0.0))
    assert R.shape == (4, 4)
    assert np.allclose(R @ [1.0, 0.0, 7.0, 1.0], [0.0, 1.0, 7.0, 1.0],
                       atol=1e-6)


@pytest.mark.parametrize("axis, v_in, v_out", [
    (0, [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
    (1, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
    (2, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])])
def test_rotation_about_each_axis_is_right_handed(axis, v_in, v_out):
    ang = np.zeros(3)
    ang[axis] = np.pi/2
    assert np.allclose(affine.rotation_matrix(ang) @ v_in, v_out, atol=1e-6)


def test_rotation_about_2d_centre():
    R = affine.rotation_matrix(np.pi, pt_c=(2.0, 3.0))
    assert R.shape == (3, 3)
    assert np.allclose(R @ [3.0, 3.0, 1.0], [1.0, 3.0, 1.0], atol=1e-5)


def test_rotation_is_orthonormal_and_inverts():
    R = affine.rotation_matrix((0.3, -0.7, 1.1))
    assert np.allclose(R @ R.T, np.identity(3), atol=1e-6)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-6)
    R_inv = affine.rotation_matrix((-1.1, 0.7, -0.3), seq='ZYX')
    assert np.allclose(R @ R_inv, np.identity(3), atol=1e-6)


def test_intrinsic_and_extrinsic_compose_in_opposite_orders():
    ang = (0.3, -0.4, 0.5)
    r = [affine.rotation_matrix(a) for a in np.diag(ang)]   # Rx, Ry, Rz
    assert np.allclose(affine.rotation_matrix(ang), r[0] @ r[1] @ r[2],
                       atol=1e-6)
    assert np.allclose(affine.rotation_matrix(ang, extrinsic=True),
                       r[2] @ r[1] @ r[0], atol=1e-6)


# ---- scaling ---------------------------------------------------------------
def test_scale_about_origin():
    S = affine.scale_matrix((2.0, 0.5))
    assert np.allclose(S @ [3.0, 4.0, 1.0], [6.0, 2.0, 1.0])


def test_scale_3d():
    S = affine.scale_matrix((2.0, 0.5, 3.0))
    assert S.shape == (4, 4)
    assert np.allclose(S @ [1.0, 2.0, 3.0, 1.0], [2.0, 1.0, 9.0, 1.0])


def test_scale_rank_padding():
    S = affine.scale_matrix((2.0, 3.0), rank=4)
    assert S.shape == (4, 4)
    assert np.allclose(S @ [1.0, 1.0, 0.0, 1.0], [2.0, 3.0, 0.0, 1.0])


def test_scale_about_centre_moves_other_points():
    S = affine.scale_matrix(2.0*np.ones(2), pt_c=(1.0, 1.0))
    assert np.allclose(S @ [2.0, 3.0, 1.0], [3.0, 5.0, 1.0])


# ---- composition and dtype -------------------------------------------------
def test_composition_order_matters():
    T = affine.translation_matrix((4.0, 0.0))
    R = affine.rotation_matrix(np.pi/2)
    pt = np.array([1.0, 0.0, 1.0])
    # R @ T: translate first, then rotate; T @ R: rotate first
    assert np.allclose(R @ T @ pt, [0.0, 5.0, 1.0], atol=1e-5)
    assert np.allclose(T @ R @ pt, [4.0, 1.0, 1.0], atol=1e-5)


def test_affine_matrices_float32():
    assert affine.translation_matrix((1, 2)).dtype == np.float32
    assert affine.rotation_matrix(0.5).dtype == np.float32
    assert affine.rotation_matrix(0.5, pt_c=(1, 2)).dtype == np.float32
    assert affine.scale_matrix((2, 3)).dtype == np.float32
    assert affine.scale_matrix((2, 3), pt_c=(1, 1)).dtype == np.float32


@pytest.mark.parametrize("rank", [2, 3, 5])
def test_affine_to_rank(rank):
    A = np.arange(9.0).reshape(3, 3)
    A_r = affine.affine_to_rank(A, rank)
    assert A_r.shape == (rank, rank)
    k = min(rank, 3)
    assert np.allclose(A_r[:k, :k], A[:k, :k])
    if rank > 3:
        assert np.allclose(A_r[3:, 3:], np.identity(rank - 3))


# ---- index coordinates and resampling --------------------------------------
def test_index_coords_values():
    # shape (2, 3) -> coords[i0, :, i1] = (i0, i1, 1)
    coords = affine.index_coords((2, 3), homogeneous=True)
    assert coords.shape == (2, 3, 3)
    assert np.allclose(coords[0, :, 0], [0, 0, 1])
    assert np.allclose(coords[1, :, 0], [1, 0, 1])
    assert np.allclose(coords[1, :, 1], [1, 1, 1])
    assert np.allclose(coords[0, :, 2], [0, 2, 1])


def test_index_coords_not_homogeneous_3d():
    coords = affine.index_coords((2, 3, 4))
    assert coords.shape == (2, 3, 3, 4)
    assert np.allclose(coords[1, 2, :, 3], [1, 2, 3])


def test_resample_translation():
    img = np.zeros((5, 5))
    img[2, 2] = 1.0
    T = affine.translation_matrix((1.0, 0.0))
    coords = affine.index_coords(img.shape, homogeneous=True)
    # pull back: out[i] = img[inv(T) @ i] moves the impulse by +1 in i0
    out = affine.resample(img, np.linalg.inv(T) @ coords, order=0)
    assert np.allclose(out[3, 2], 1.0)
    assert np.count_nonzero(out) == 1


def test_resample_outside_boundary():
    img = np.ones((5, 5))
    T = affine.translation_matrix((10.0, 0.0))
    coords = affine.index_coords(img.shape, homogeneous=True)
    out = affine.resample(img, np.linalg.inv(T) @ coords)
    assert np.allclose(out, 0.0)


def test_resample_rotation_about_centre_3d():
    img = np.zeros((9, 9, 5))
    img[6, 4, 2] = 1.0                    # 2 voxels from the centre in i0
    R = affine.rotation_matrix((0.0, 0.0, np.pi/2), pt_c=(4.0, 4.0, 2.0))
    coords = affine.index_coords(img.shape, homogeneous=True)
    out = affine.resample(img, np.linalg.inv(R) @ coords, order=0)
    # +90 degrees about axis 2 takes +i0 to +i1
    assert out[4, 6, 2] == pytest.approx(1.0)
    assert np.count_nonzero(out) == 1


def test_resample_linear_interpolates_half_shift():
    img = np.zeros((4, 6))
    img[:, 2] = 1.0
    T = affine.translation_matrix((0.0, 0.5))
    coords = affine.index_coords(img.shape, homogeneous=True)
    out = affine.resample(img, np.linalg.inv(T) @ coords, order=1)
    assert np.allclose(out[:, 2], 0.5) and np.allclose(out[:, 3], 0.5)


# ---- existing tests ---------------------------------------------------------
def test_rotation_about_centre_keeps_centre_fixed():
    pt_c = np.array([5.0, 6.0, 7.0])
    R = affine.rotation_matrix((0.1, 0.2, 0.3), pt_c=pt_c)
    assert R.shape == (4, 4)
    assert np.allclose(R @ np.append(pt_c, 1.0), np.append(pt_c, 1.0),
                       atol=1e-5)


def test_full_turn_is_identity():
    assert np.allclose(affine.rotation_matrix(2*np.pi), np.identity(3),
                       atol=1e-6)


def test_rotation_extrinsic_flag():
    ang = (0.1, -0.2, 0.3)
    intr = Rotation.from_euler("XYZ", ang).as_matrix()
    extr = Rotation.from_euler("xyz", ang).as_matrix()
    assert np.allclose(affine.rotation_matrix(ang), intr, atol=1e-6)
    assert np.allclose(affine.rotation_matrix(ang, extrinsic=True), extr,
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
    img = np.random.default_rng(2).random((6, 7, 8))
    out = affine.resample(img, affine.index_coords(img.shape, True))
    assert np.allclose(out, img)


# ---- homographies -----------------------------------------------------
def test_homography_defaults_are_identity():
    assert np.allclose(affine.homography_matrix(), np.identity(3))


def test_homography_in_plane_matches_rotation_matrix():
    pt_c = (9.5, 12.5)
    H = affine.homography_matrix(ang=0.4, pt_c=pt_c)
    assert np.allclose(H, affine.rotation_matrix(0.4, pt_c=pt_c), atol=1e-6)


def test_homography_scale_keeps_centre_fixed():
    H = affine.homography_matrix(scale=(2.0, 0.5), pt_c=(3.0, 4.0))
    assert np.allclose(H @ [3.0, 4.0, 1.0], [3.0, 4.0, 1.0])


def test_homography_bad_angles():
    with pytest.raises(ValueError):
        affine.homography_matrix(ang=(0.1, 0.2))


def test_warp_translation_moves_impulse():
    img = np.zeros((20, 24))
    img[10, 12] = 1.0
    out = affine.warp_homography(img, affine.translation_matrix((3, -2)))
    assert out[13, 10] == pytest.approx(1.0)
    assert out.sum() == pytest.approx(1.0)


def test_warp_perspective_round_trip():
    x = np.linspace(-1, 1, 48)
    img = np.exp(-4.0*(x[:, None]**2 + x[None, :]**2))
    H = affine.homography_matrix(ang=(0.05, -0.05, 0.2), pt_c=23.5,
                                 focal=0.05)
    back = affine.warp_homography(affine.warp_homography(img, H, order=3),
                                  np.linalg.inv(H), order=3)
    assert np.abs(back - img)[8:-8, 8:-8].max() < 1e-3


def test_warp_perspective_moves_point_as_projected():
    H = affine.homography_matrix(ang=(0.3, 0.0, 0.0), pt_c=15.5,
                                 focal=0.05)
    img = np.zeros((32, 32))
    img[20, 9] = 1.0
    out = affine.warp_homography(img, H)
    p = H @ [20.0, 9.0, 1.0]
    p = p[:2]/p[2]
    assert not np.allclose(p, (20.0, 9.0), atol=1.0)  # it does move
    peak = np.array(np.unravel_index(np.argmax(out), out.shape))
    assert np.allclose(peak, p, atol=1.0)


def test_homography_centre_and_translation_in_pixels():
    H = affine.homography_matrix(t_vec=(2.0, -1.0), ang=0.5,
                                 pt_c=(7.0, 9.0), scale=1.3, focal=0.05)
    p = H @ [7.0, 9.0, 1.0]
    assert np.allclose(p[:2]/p[2], (9.0, 8.0))


def test_warp_integer_image_and_errors():
    out = affine.warp_homography(np.ones((5, 6), dtype=np.uint8),
                                 np.identity(3))
    assert out.dtype == float and np.allclose(out, 1.0)
    with pytest.raises(ValueError):
        affine.warp_homography(np.ones((3, 4, 5)), np.identity(3))
    with pytest.raises(ValueError):
        affine.warp_homography(np.ones((3, 4)), np.identity(4))

