"""Tests for vir.proj: adjointness, analytic sinograms, layouts, errors.

Sizes are small so the tests also run without numba. Tests marked
needs_numba use realistic sizes and run only when numba is installed.
"""

import numpy as np
import pytest

from vir import phantoms
from vir.proj import analytic_sino as asn
from vir.proj import dd, pd, pf, rd

needs_numba = pytest.mark.skipif(not pf.HAVE_NUMBA,
                                 reason="numba not installed")

RNG = np.random.default_rng(0)
ANG = np.linspace(0, 2*np.pi, 7, endpoint=False) + 0.1
DSO, DSD = 30.0, 50.0
SQ = dict(du=1.1, dv=1.2, dsrc_p=0.7, dsrc_z=0.9, su=0.2, sv=0.1,
          ssrc_p=0.3, ssrc_z=-0.2)


def _adjoint_err(A, At, x, y_shape):
    """Return |<Ax, y> - <x, A^T y>| relative to <Ax, y>."""
    y = RNG.random(y_shape).astype(np.float32)
    lhs = float(np.sum(A(x).astype(float)*y))
    rhs = float(np.sum(x.astype(float)*At(y)))
    return abs(lhs - rhs)/abs(lhs)


# ---- adjointness ------------------------------------------------------------
IMG2 = RNG.random((10, 9)).astype(np.float32)
VOL = RNG.random((7, 7, 5)).astype(np.float32)

PAIRS_2D = [
    ("rd par", lambda x: rd.rd_fp_par_2d(x, ANG, 13, 0.9, 0.3),
     lambda y: rd.rd_bp_par_2d(y, ANG, IMG2.shape, 0.9, 0.3, norm=False)),
    ("rd par joseph",
     lambda x: rd.rd_fp_par_2d(x, ANG, 13, 0.9, 0.3, joseph=True),
     lambda y: rd.rd_bp_par_2d(y, ANG, IMG2.shape, 0.9, 0.3, joseph=True,
                               norm=False)),
    ("rd fan", lambda x: rd.rd_fp_fan_2d(x, ANG, 13, DSO, DSD, 1.3),
     lambda y: rd.rd_bp_fan_2d(y, ANG, IMG2.shape, DSO, DSD, 1.3,
                               norm=False)),
    ("pd par", lambda x: pd.pd_fp_par_2d(x, ANG, 13, 0.9, 0.3),
     lambda y: pd.pd_bp_par_2d(y, ANG, IMG2.shape, 0.9, 0.3, norm=False)),
    ("pd fan", lambda x: pd.pd_fp_fan_2d(x, ANG, 13, DSO, DSD, 1.3),
     lambda y: pd.pd_bp_fan_2d(y, ANG, IMG2.shape, DSO, DSD, 1.3,
                               norm=False)),
    ("dd par", lambda x: dd.dd_fp_par_2d(x, ANG, 13, 0.9, 0.3),
     lambda y: dd.dd_bp_par_2d(y, ANG, IMG2.shape, 0.9, 0.3, norm=False)),
    ("dd fan", lambda x: dd.dd_fp_fan_2d(x, ANG, 13, DSO, DSD, 1.3),
     lambda y: dd.dd_bp_fan_2d(y, ANG, IMG2.shape, DSO, DSD, 1.3,
                               norm=False)),
]


@pytest.mark.parametrize("name, A, At", PAIRS_2D, ids=[p[0] for p in
                                                        PAIRS_2D])
def test_adjoint_2d(name, A, At):
    assert _adjoint_err(A, At, IMG2, (ANG.size, 13)) < 1e-5


PAIRS_3D = [
    ("rd cone", lambda x: rd.rd_fp_cone_3d(x, ANG[:3], 9, 7, DSO, DSD, 1.4,
                                           1.2, 0.2, -0.1),
     lambda y: rd.rd_bp_cone_3d(y, ANG[:3], VOL.shape, DSO, DSD, 1.4, 1.2,
                                0.2, -0.1, norm=False)),
    ("rd cone joseph",
     lambda x: rd.rd_fp_cone_3d(x, ANG[:3], 9, 7, DSO, DSD, joseph=True),
     lambda y: rd.rd_bp_cone_3d(y, ANG[:3], VOL.shape, DSO, DSD,
                                joseph=True, norm=False)),
    ("pd cone", lambda x: pd.pd_fp_cone_3d(x, ANG[:3], 9, 7, DSO, DSD, 1.4,
                                           1.2),
     lambda y: pd.pd_bp_cone_3d(y, ANG[:3], VOL.shape, DSO, DSD, 1.4, 1.2,
                                norm=False)),
    ("dd cone", lambda x: dd.dd_fp_cone_3d(x, ANG[:3], 9, 7, DSO, DSD, 1.4,
                                           1.2),
     lambda y: dd.dd_bp_cone_3d(y, ANG[:3], VOL.shape, DSO, DSD, 1.4, 1.2,
                                norm=False)),
    ("dd cone upsample",
     lambda x: dd.dd_fp_cone_3d(x, ANG[:2], 9, 7, DSO, DSD, upsample=2),
     lambda y: dd.dd_bp_cone_3d(y, ANG[:2], VOL.shape, DSO, DSD,
                                norm=False, upsample=2)),
]


@pytest.mark.parametrize("name, A, At", PAIRS_3D, ids=[p[0] for p in
                                                        PAIRS_3D])
def test_adjoint_cone(name, A, At):
    na = 2 if "upsample" in name else 3
    assert _adjoint_err(A, At, VOL, (na, 7, 9)) < 1e-5


@pytest.mark.parametrize("module, joseph", [(rd, False), (rd, True),
                                            (dd, None)])
def test_adjoint_square(module, joseph):
    kw = {} if joseph is None else {"joseph": joseph}
    vol = VOL[:, :, :4]
    name = "rd" if module is rd else "dd"
    fp = getattr(module, f"{name}_fp_square")
    bp = getattr(module, f"{name}_bp_square")
    err = _adjoint_err(
        lambda x: fp(x, 7, 5, 4, 3, 20.0, 35.0, **SQ, **kw),
        lambda y: bp(y, vol.shape, 20.0, 35.0, norm=False, **SQ, **kw),
        vol, (4, 4, 3, 5, 7))
    assert err < 1e-5


# ---- agreement with analytic sinograms --------------------------------------
# dd and pd return bin averages, compared with the analytic bin average of
# the true shape; the tolerance covers the voxelisation of these coarse
# phantoms. rd samples one line per bin, which sees the voxel staircase
# directly, so it is checked against a brute-force integral of the same
# voxel image along the same lines (exact up to the sampling step).
def _voxel_line_integrals(img, d_pix, pt_src, pt_trg, idx_list, n_t=400001):
    """Integrate a voxel image along selected lines by dense sampling."""
    shape = np.array(img.shape)
    full = np.broadcast_shapes(pt_src.shape, pt_trg.shape)
    pt_src = np.broadcast_to(pt_src, full)
    pt_trg = np.broadcast_to(pt_trg, full)
    out = []
    for idx in idx_list:
        p0 = pt_src[idx].reshape(-1, 3)[0]
        r_vec = pt_trg[idx].reshape(-1, 3)[0] - p0
        r_hat = r_vec/np.linalg.norm(r_vec)
        # sample a window around the image centre
        t_c = -np.dot(p0, r_hat)
        half = d_pix*np.linalg.norm(shape)
        t = np.linspace(t_c - half, t_c + half, n_t)
        pts = p0[:img.ndim] + t[:, None]*r_hat[:img.ndim]
        ijk = np.floor(pts/d_pix + shape/2).astype(int)
        ok = np.all((ijk >= 0) & (ijk < shape), axis=1)
        vals = np.zeros(t.size)
        vals[ok] = img[tuple(ijk[ok].T)]
        out.append(np.trapezoid(vals, t))
    return np.array(out)


def _pick_bins(ref, n=6):
    """Return n bin indices where the reference is clearly non-zero."""
    idx = np.argwhere(ref > 0.2*ref.max())
    return [tuple(i) for i in idx[np.linspace(0, len(idx) - 1, n).astype(int)]]


def test_par_2d_matches_circle():
    C = (1.0, -1.5, 3.0)
    d_pix, nu, du = 0.25, 17, 0.5
    img = phantoms.voxelize_circle(C, (40, 40), d_pix)
    u_arr = pf.det_censpace(nu, du, 0.25)
    ref = asn.circle_sino_par_2d(C, ANG, u_arr, du, n_sub=6)
    for fp in (dd.dd_fp_par_2d, pd.pd_fp_par_2d):
        sino = fp(img, ANG, nu, du, 0.25, d_pix)
        assert np.abs(sino - ref).max() < 0.03*ref.max()

    sino = rd.rd_fp_par_2d(img, ANG, nu, du, 0.25, d_pix)
    pt_src, pt_trg = asn._parallel_ends(ANG, u_arr[:, None], np.zeros((1, 1)))
    bins = _pick_bins(ref)
    brute = _voxel_line_integrals(img, d_pix, pt_src[:, 0, :, 0],
                                  pt_trg[:, 0, :, 0], bins)
    assert np.allclose([sino[b] for b in bins], brute, rtol=2e-3)


def test_fan_2d_matches_circle():
    C = (1.0, -1.5, 3.0)
    d_pix, nu, du = 0.25, 19, 0.8
    img = phantoms.voxelize_circle(C, (40, 40), d_pix)
    u_arr = pf.det_censpace(nu, du, -0.3)
    ref = asn.circle_sino_fan_2d(C, ANG, u_arr, DSO, DSD, du, n_sub=6)
    for fp in (dd.dd_fp_fan_2d, pd.pd_fp_fan_2d):
        sino = fp(img, ANG, nu, DSO, DSD, du, -0.3, d_pix)
        assert np.abs(sino - ref).max() < 0.03*ref.max()

    sino = rd.rd_fp_fan_2d(img, ANG, nu, DSO, DSD, du, -0.3, d_pix)
    pt_src, pt_trg = asn._circular_ends(ANG, u_arr[:, None],
                                        np.zeros((1, 1)), DSO, DSD)
    bins = _pick_bins(ref)
    brute = _voxel_line_integrals(img, d_pix, pt_src[:, 0, :, 0],
                                  pt_trg[:, 0, :, 0], bins)
    assert np.allclose([sino[b] for b in bins], brute, rtol=2e-3)


def test_cone_3d_matches_sphere():
    S = (0.5, -0.5, 0.3, 2.5)
    d_pix, nu, nv, du, dv = 0.5, 11, 9, 1.0, 1.0
    vol = phantoms.voxelize_sphere(S, (14, 14, 12), d_pix)
    ang = ANG[:3]
    u_arr = pf.det_censpace(nu, du, 0.2)
    v_arr = pf.det_censpace(nv, dv, -0.1)
    ref = asn.sphere_sino_cone_3d(S, ang, u_arr, v_arr, DSO, DSD, du, dv,
                                  n_sub=4)
    for fp in (dd.dd_fp_cone_3d, pd.pd_fp_cone_3d):
        sino = fp(vol, ang, nu, nv, DSO, DSD, du, dv, 0.2, -0.1, d_pix)
        assert sino.shape == (3, nv, nu)
        assert np.abs(sino - ref).max() < 0.07*ref.max()
        assert sino.sum() == pytest.approx(ref.sum(), rel=0.01)

    sino = rd.rd_fp_cone_3d(vol, ang, nu, nv, DSO, DSD, du, dv, 0.2, -0.1,
                            d_pix)
    pt_src, pt_trg = asn._circular_ends(ang, u_arr[:, None],
                                        v_arr[:, None], DSO, DSD)
    bins = _pick_bins(ref)
    brute = _voxel_line_integrals(vol, d_pix, pt_src[..., 0, 0, :],
                                  pt_trg[..., 0, 0, :], bins)
    assert np.allclose([sino[b] for b in bins], brute, rtol=2e-3)


def test_sinogram_layout_is_view_row_column():
    # At ang = 0 the u axis is +y and v is +z: a sphere at y > 0, z > 0
    # lands right of centre along the last axis and above centre along
    # the row axis
    S = (0.0, 1.5, 1.0, 1.0)
    d_pix, nu, nv = 0.5, 15, 11
    vol = phantoms.voxelize_sphere(S, (12, 12, 10), d_pix)
    u_arr = pf.det_censpace(nu, 1.0, 0.0)
    v_arr = pf.det_censpace(nv, 1.0, 0.0)
    views = [m(vol, [0.0], nu, nv, DSO, DSD, d_pix=d_pix)[0]
             for m in (rd.rd_fp_cone_3d, pd.pd_fp_cone_3d,
                       dd.dd_fp_cone_3d)]
    views.append(asn.sphere_sino_cone_3d(S, [0.0], u_arr, v_arr, DSO,
                                         DSD)[0])
    for fp in (rd.rd_fp_square, dd.dd_fp_square):
        views.append(fp(vol, nu, nv, 1, 1, DSO, DSD, d_pix=d_pix)[0, 0, 0])
    for view in views:
        assert view.shape == (nv, nu)
        assert view.sum(axis=0).argmax() > nu//2     # u: last axis
        assert view.sum(axis=1).argmax() > nv//2     # v: rows


def test_square_layout_and_values_match_sphere():
    S = (0.4, -0.6, 0.2, 2.0)
    d_pix = 0.5
    vol = phantoms.voxelize_sphere(S, (12, 12, 10), d_pix)
    args = (9, 7, 5, 3, 20.0, 35.0)
    ref = asn.sphere_sino_square(S, *args, **SQ, n_sub=4)
    sino_dd = dd.dd_fp_square(vol, *args, **SQ, d_pix=d_pix)
    sino_rd = rd.rd_fp_square(vol, *args, **SQ, d_pix=d_pix)
    assert sino_dd.shape == sino_rd.shape == (4, 5, 3, 7, 9)
    assert np.abs(sino_dd - ref).max() < 0.1*ref.max()
    assert sino_dd.sum() == pytest.approx(ref.sum(), rel=0.01)

    pt_src, pt_trg, _, _ = asn._square_ends(*args, **SQ, n_sub=1)
    bins = _pick_bins(ref)
    brute = _voxel_line_integrals(vol, d_pix, pt_src[..., 0, 0, :],
                                  pt_trg[..., 0, 0, :], bins)
    assert np.allclose([sino_rd[b] for b in bins], brute, rtol=2e-3)


def test_ellipse_reduces_to_circle_and_rotates():
    u_arr = np.linspace(-5, 5, 21)
    circ = asn.circle_sino_par_2d((1, 2, 3), ANG, u_arr)
    ell = asn.ellipse_sino_par_2d((1, 2, 3, 3, 0.7), ANG, u_arr)
    assert np.allclose(circ, ell)
    # a and b swap when theta turns by pi/2
    e1 = asn.ellipse_sino_par_2d((0, 0, 4, 2, 0.0), ANG, u_arr)
    e2 = asn.ellipse_sino_par_2d((0, 0, 2, 4, np.pi/2), ANG, u_arr)
    assert np.allclose(e1, e2)
    # area: integral over u of a parallel projection is pi*a*b
    u_fine = np.linspace(-5, 5, 4001)
    proj = asn.ellipse_sino_par_2d((0.5, 0, 4, 2, 0.3), [0.4], u_fine)[0]
    assert np.trapezoid(proj, u_fine) == pytest.approx(np.pi*8, rel=1e-4)


def test_sphere_par_3d_matches_circle_through_centre():
    S = (1.0, -0.5, 0.0, 3.0)
    u_arr = np.linspace(-4, 4, 17)
    sino = asn.sphere_sino_par_3d(S, ANG, u_arr, [0.0])
    circ = asn.circle_sino_par_2d((1.0, -0.5, 3.0), ANG, u_arr)
    assert np.allclose(sino[:, 0, :], circ)


def test_sphere_frustum_volumes_sum_to_sphere():
    S = (0.5, -0.3, 0.2, 2.0)
    u_bnd = np.linspace(-6, 6, 13)
    v_bnd = np.linspace(-6, 6, 13)
    vol = asn.sphere_volume_cone_3d(S, [0.3], u_bnd, v_bnd, DSO, DSD)
    assert vol.sum() == pytest.approx(4/3*np.pi*8, rel=1e-3)


def test_polyhedron_frustum_volumes_sum_to_box():
    P = asn.box_planes((0.2, -0.1, 0.3), (2.0, 1.5, 1.0))
    u_bnd = np.linspace(-3, 3, 5)
    v_bnd = np.linspace(-3, 3, 4)
    vol = asn.polyhedron_volume_cone_3d(P, [0.2], u_bnd, v_bnd, DSO, DSD)
    assert vol.sum() == pytest.approx(3.0, rel=1e-6)


def test_polyhedron_chords_and_vertices():
    P = asn.box_planes((0, 0, 0), (2, 4, 6))
    assert len(asn.polyhedron_vertices(P)) == 8
    L = asn.polyhedron_chords(P, [[-10, 0, 0], [0, -10, 0]],
                              [[10, 0, 0], [0, 10, 0]])
    assert np.allclose(L, [2, 4])


def test_voxelize_sphere_volume():
    vol = phantoms.voxelize_sphere((0.3, -0.2, 0.1, 3.0), (16, 16, 16), 0.5)
    assert vol.sum()*0.5**3 == pytest.approx(4/3*np.pi*27, rel=1e-3)


# ---- input checks -----------------------------------------------------------
def test_fov_check():
    with pytest.raises(ValueError, match="DSO"):
        rd.rd_fp_fan_2d(np.ones((40, 40)), ANG, 9, 10.0, 20.0)


def test_square_needs_square_volume_and_layout():
    with pytest.raises(ValueError, match="nx == ny"):
        dd.dd_fp_square(np.ones((6, 5, 4)), 5, 5, 3, 2, 20.0, 35.0)
    with pytest.raises(ValueError, match="expected"):
        dd.dd_bp_square(np.ones((3, 2, 5, 5, 4)), (6, 6, 4), 20.0, 35.0)


def test_block_sum_is_adjoint_of_upsample():
    x = RNG.random((3, 4, 2))
    y = RNG.random((6, 8, 4))
    assert np.sum(pf.upsample(x, 2)*y) == pytest.approx(
        np.sum(x*pf.block_sum(y, 2)))


# ---- realistic sizes, numba only --------------------------------------------
@needs_numba
def test_numba_par_and_cone_against_analytic():
    C = (3.0, -5.0, 8.0)
    ang = np.linspace(0, np.pi, 90, endpoint=False)
    img = phantoms.voxelize_circle(C, (256, 256), 0.125)
    u_arr = pf.det_censpace(129, 0.25, 0.0)
    ref = asn.circle_sino_par_2d(C, ang, u_arr, 0.25, n_sub=6)
    # Edge bins carry the pixel staircase (max ~1% here, halving with
    # d_pix); the mean error shows the projector itself
    for fp in (dd.dd_fp_par_2d, pd.pd_fp_par_2d):
        err = np.abs(fp(img, ang, 129, 0.25, 0.0, 0.125) - ref)
        assert err.max() < 0.03*ref.max()
        assert err.mean() < 1e-3*ref.max()

    S = (2.0, -3.0, 0.5, 6.0)
    vol = phantoms.voxelize_sphere(S, (64, 64, 32), 0.4)
    ang = np.linspace(0, 2*np.pi, 16, endpoint=False)
    u_arr = pf.det_censpace(65, 0.8, 0.0)
    v_arr = pf.det_censpace(33, 0.8, 0.0)
    ref = asn.sphere_sino_cone_3d(S, ang, u_arr, v_arr, 60.0, 100.0, 0.8,
                                  0.8, n_sub=3)
    sino = dd.dd_fp_cone_3d(vol, ang, 65, 33, 60.0, 100.0, 0.8, 0.8,
                            d_pix=0.4)
    err = np.abs(sino - ref)
    assert err.max() < 0.06*ref.max()
    assert err.mean() < 3e-3*ref.max()


@needs_numba
def test_numba_square_parallel_kernels_are_adjoint():
    vol = RNG.random((32, 32, 16)).astype(np.float32)
    args = (33, 17, 24, 4, 60.0, 100.0)
    s = dd.dd_fp_square(vol, *args)
    y = RNG.random(s.shape).astype(np.float32)
    b = dd.dd_bp_square(y, vol.shape, 60.0, 100.0, norm=False)
    lhs = np.sum(s.astype(float)*y)
    assert lhs == pytest.approx(np.sum(vol.astype(float)*b), rel=1e-5)
