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
LN = dict(du=1.1, dv=1.2, su=0.2, sv=0.1)
SRC_P = pf.censpace(4, 0.7, 0.3)           # line-geometry sources
SRC_Z = pf.censpace(3, 0.9, -0.2)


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
def test_adjoint_line(module, joseph):
    kw = {} if joseph is None else {"joseph": joseph}
    vol = VOL[:, :, :4]
    name = "rd" if module is rd else "dd"
    fp = getattr(module, f"{name}_fp_line")
    bp = getattr(module, f"{name}_bp_line")
    err = _adjoint_err(
        lambda x: fp(x, 7, 5, SRC_P, SRC_Z, 20.0, 35.0, **LN, **kw),
        lambda y: bp(y, vol.shape, SRC_P, SRC_Z, 20.0, 35.0, norm=False,
                     **LN, **kw),
        vol, (4, 3, 5, 7))
    assert err < 1e-5


def test_adjoint_line_wide_sources_with_masks():
    vol = VOL[:, :, :4]
    m_p = RNG.random((4, 7, 5)) > 0.3
    m_z = RNG.random((3, 5, 5)) > 0.3
    kw = dict(wsrc_p=0.6, wsrc_z=0.8, nsrc_lets=5, src_lets_mask_p=m_p,
              src_lets_mask_z=m_z, **LN)
    err = _adjoint_err(
        lambda x: dd.dd_fp_line(x, 7, 5, SRC_P, SRC_Z, 20.0, 35.0, **kw),
        lambda y: dd.dd_bp_line(y, vol.shape, SRC_P, SRC_Z, 20.0, 35.0,
                                norm=False, **kw),
        vol, (4, 3, 5, 7))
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
    for fp in (rd.rd_fp_line, dd.dd_fp_line):
        views.append(fp(vol, nu, nv, [0.0], [0.0], DSO, DSD,
                        d_pix=d_pix)[0, 0])
    for view in views:
        assert view.shape == (nv, nu)
        assert view.sum(axis=0).argmax() > nu//2     # u: last axis
        assert view.sum(axis=1).argmax() > nv//2     # v: rows


def test_line_layout_and_values_match_sphere():
    S = (0.4, -0.6, 0.2, 2.0)
    d_pix = 0.5
    vol = phantoms.voxelize_sphere(S, (12, 12, 10), d_pix)
    src_p, src_z = pf.censpace(5, 0.7, 0.3), pf.censpace(3, 0.9, -0.2)
    args = (9, 7, src_p, src_z, 20.0, 35.0)
    ref = asn.sphere_sino_line(S, *args, **LN, n_sub=4)
    sino_dd = dd.dd_fp_line(vol, *args, **LN, d_pix=d_pix)
    sino_rd = rd.rd_fp_line(vol, *args, **LN, d_pix=d_pix)
    assert sino_dd.shape == sino_rd.shape == (5, 3, 7, 9)
    assert np.abs(sino_dd - ref).max() < 0.1*ref.max()
    assert sino_dd.sum() == pytest.approx(ref.sum(), rel=0.01)

    u = pf.det_censpace(9, LN["du"], LN["su"])
    v = pf.det_censpace(7, LN["dv"], LN["sv"])
    p, z, vv, uu = np.meshgrid(src_p, src_z, v, u, indexing="ij")
    pt_src = np.stack([20.0 + 0*p, p, z], -1)
    pt_trg = np.stack([-15.0 + 0*p, p + uu, z + vv], -1)
    bins = _pick_bins(ref)
    brute = _voxel_line_integrals(vol, d_pix, pt_src, pt_trg, bins)
    assert np.allclose([sino_rd[b] for b in bins], brute, rtol=2e-3)


def test_line_wide_source_is_mean_of_point_sources():
    vol = RNG.random((8, 8, 6)).astype(np.float32)
    args = (9, 7, SRC_P, SRC_Z, 20.0, 35.0)
    wide = dd.dd_fp_line(vol, *args, **LN, wsrc_p=0.6, wsrc_z=0.4)
    n = 24
    acc = np.zeros_like(wide)
    for tp in ((np.arange(n) + 0.5)/n - 0.5)*0.6:
        for tz in ((np.arange(n) + 0.5)/n - 0.5)*0.4:
            acc += dd.dd_fp_line(vol, 9, 7, SRC_P + tp, SRC_Z + tz, 20.0,
                                 35.0, **LN)
    assert np.abs(wide - acc/n**2).max() < 1e-3*wide.max()


def test_line_masks_drop_sourcelets():
    vol = RNG.random((8, 8, 6)).astype(np.float32)
    m_p = np.ones((4, 9, 2), bool)
    m_p[:, :, 1] = False                 # keep only the first half
    m_z = np.ones((3, 7, 1), bool)
    half = dd.dd_fp_line(vol, 9, 7, SRC_P, SRC_Z, 20.0, 35.0, **LN,
                         wsrc_p=0.6, nsrc_lets=2, src_lets_mask_p=m_p)
    shifted = dd.dd_fp_line(vol, 9, 7, SRC_P - 0.15, SRC_Z, 20.0, 35.0,
                            **LN, wsrc_p=0.3)
    assert np.allclose(half, shifted, rtol=1e-5, atol=1e-6)
    m_p[0, 3] = False
    none = dd.dd_fp_line(vol, 9, 7, SRC_P, SRC_Z, 20.0, 35.0, **LN,
                         wsrc_p=0.6, nsrc_lets=2, src_lets_mask_p=m_p)
    assert np.all(none[0, :, :, 3] == 0)
    with pytest.raises(ValueError, match="mask"):
        dd.dd_fp_line(vol, 9, 7, SRC_P, SRC_Z, 20.0, 35.0, wsrc_p=0.6,
                      nsrc_lets=2, src_lets_mask_p=m_z)


def test_line_rotations_give_the_other_views():
    """The volume rotated by -k*pi/2 is the view from angle k*pi/2."""
    vol = RNG.random((8, 8, 4)).astype(np.float32)
    ang = np.pi/2
    cone = dd.dd_fp_cone_3d(vol, [ang], 9, 5, 20.0, 35.0, 1.1, 1.2)[0]
    line = dd.dd_fp_line(np.rot90(vol, -1, axes=(0, 1)), 9, 5, [0.0],
                         [0.0], 20.0, 35.0, 1.1, 1.2)[0, 0]
    assert np.allclose(line, cone, rtol=1e-4, atol=1e-5*cone.max())


def test_polyhedron_line_numba_and_numpy_agree():
    P = asn.box_planes(np.array([0.5, 1.0, 0.0]), np.array([8.0, 6.0, 5.0]))
    m_p = RNG.random((4, 9, 3)) > 0.3
    m_z = RNG.random((3, 7, 3)) > 0.3
    kw = dict(n_sub=2, wsrc_p=1.2, wsrc_z=0.8, nsrc_lets=3,
              src_lets_mask_p=m_p, src_lets_mask_z=m_z, **LN)
    a = asn.polyhedron_sino_line(P, 9, 7, SRC_P, SRC_Z, 30.0, 8.0, **kw)
    setup = asn._line_setup(9, 7, SRC_P, SRC_Z, LN["du"], LN["dv"],
                            LN["su"], LN["sv"], 2, 3, 1.2, 0.8, m_p, m_z)
    b = asn._line_chords(lambda s, t: asn.polyhedron_chords(P, s, t),
                         *setup, 30.0, 8.0)
    assert np.allclose(a, b, atol=1e-10)
    assert a.max() > 1.0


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


def test_line_checks_volume_and_layout():
    with pytest.raises(ValueError, match="in front of the sources"):
        dd.dd_fp_line(np.ones((60, 5, 4)), 5, 5, SRC_P, SRC_Z, 20.0, 35.0)
    with pytest.raises(ValueError, match="expected"):
        dd.dd_bp_line(np.ones((3, 2, 5, 5)), (6, 6, 4), SRC_P, SRC_Z, 20.0,
                      35.0)
    with pytest.raises(ValueError, match="expected"):
        rd.rd_bp_line(np.ones((3, 2, 5, 5)), (6, 6, 4), SRC_P, SRC_Z, 20.0,
                      35.0)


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
def test_numba_line_parallel_kernels_are_adjoint():
    vol = RNG.random((32, 32, 16)).astype(np.float32)
    args = (33, 17, pf.censpace(24), pf.censpace(4), 60.0, 100.0)
    kw = dict(wsrc_p=0.8, wsrc_z=0.5, nsrc_lets=4)
    s = dd.dd_fp_line(vol, *args, **kw)
    y = RNG.random(s.shape).astype(np.float32)
    b = dd.dd_bp_line(y, vol.shape, *args[2:], norm=False, **kw)
    lhs = np.sum(s.astype(float)*y)
    assert lhs == pytest.approx(np.sum(vol.astype(float)*b), rel=1e-5)
