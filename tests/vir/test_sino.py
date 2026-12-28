"""Tests for vir.sino: rotation, calibration and helical resampling."""

import numpy as np
import pytest

from vir.acq import Scan
from vir.proj import analytic_sino as asn
from vir.proj import rd
from vir.sino import calibration as cal
from vir.sino import helical as hel
from vir.sino import rotation as rot

RNG = np.random.default_rng(0)
ANG = np.linspace(0, 2*np.pi, 120, endpoint=False)


# ---- rotation ---------------------------------------------------------------
def _circle_sino(x0, y0, su, nu=81, du=0.5, r=1.5):
    """Parallel sinogram of a small circle, detector shifted by su bins."""
    u_arr = (np.arange(nu) - (nu - 1)/2 + su)*du
    return asn.circle_sino_par_2d((x0, y0, r), ANG, u_arr, du, n_sub=4)


def test_fit_recovers_centre_and_position():
    x0, y0, su = 3.0, -4.0, 2.5
    sino = _circle_sino(x0, y0, su)
    offset, amplitude, phase, err = rot.fit_cog_sine(sino, ANG)
    # The rotation centre projects to u = 0, i.e. bin (nu - 1)/2 - su
    assert offset == pytest.approx(40.0 - su, abs=1e-3)
    assert amplitude*0.5 == pytest.approx(np.hypot(x0, y0), rel=1e-3)
    assert (amplitude*np.sin(phase)*0.5,
            amplitude*np.cos(phase)*0.5) == pytest.approx((x0, y0), abs=1e-3)
    assert 0 <= phase < 2*np.pi and err < 1e-4


def test_fit_with_u_arr_and_view_subset():
    sino = _circle_sino(1.0, 2.0, 0.0)
    u_arr = (np.arange(81) - 40)*0.5
    p_all = rot.fit_cog_sine(sino, ANG, u_arr)
    p_even = rot.fit_cog_sine(sino, ANG, u_arr, ia=slice(0, None, 2))
    assert p_all[0] == pytest.approx(0.0, abs=1e-6)
    assert np.allclose(p_all[:3], p_even[:3], atol=5e-3)


def test_cog_nan_for_empty_views_and_rows():
    sino = np.zeros((6, 3, 5))
    sino[:, 1, 2] = 1.0
    cog = rot.center_of_gravity(sino)
    assert np.all(cog[:, 1] == 2) and np.all(np.isnan(cog[:, [0, 2]]))
    params = rot.fit_cog_sine(sino, ANG[:6])
    assert np.all(np.isnan(params[0])) and np.all(np.isnan(params[2]))


def test_estimate_wobble_amplitude_rises_with_row():
    nv = 5
    sino = np.stack([_circle_sino(2.0*(1 + 0.3*iv), 0.0, 0.0)
                     for iv in range(nv)], axis=1)
    wave = rot.estimate_wobble(sino, ANG)
    assert wave.shape == (nv, 3)
    assert np.all(np.diff(wave[:, 1]) > 0)
    assert np.allclose(wave[:, 2], wave[0, 2])


def test_air_normalize_exact_for_linear_air():
    p = np.r_[np.zeros(14), np.hanning(25)*2, np.zeros(14)]
    air = 1000.0*np.linspace(0.8, 1.2, p.size)
    raw = np.tile(air*np.exp(-p), (4, 1))
    assert np.allclose(rot.air_normalize(raw, n_air=10), p)
    assert np.allclose(rot.air_normalize(raw, n_air=10, log=False),
                       np.exp(-p))
    raw_skip = np.pad(raw, ((0, 0), (3, 3)), constant_values=7.0)
    assert np.allclose(rot.air_normalize(raw_skip, n_air=10, n_skip=3), p)
    assert np.allclose(rot.air_normalize(np.full((2, 5), 50.0), 0, i0=100.0),
                       np.log(2))
    with pytest.raises(ValueError, match="i0"):
        rot.air_normalize(raw, n_air=0)
    with pytest.raises(ValueError, match="overlap"):
        rot.air_normalize(raw, n_air=30)


def test_shift_and_correct_rotation_axis():
    nv = 4
    sino = np.stack([_circle_sino(2.0, -1.0, 0.0)]*nv, axis=1)
    jitter = RNG.uniform(-1.5, 1.5, ANG.size)
    jitter -= jitter.mean()
    shaken = rot.shift_sino(sino, jitter)
    assert np.allclose(rot.center_of_gravity(shaken)[:, 0]
                       - rot.center_of_gravity(sino)[:, 0], jitter,
                       atol=0.02)
    fixed, err = rot.correct_rotation_axis(shaken, ANG)
    # A sine fit absorbs the part of the jitter that is itself a sine
    # (offset, cos, sin), so only the rest is found; what remains (0.02)
    # is the binned circle's own departure from a sine
    basis = np.stack([np.ones_like(ANG), np.cos(ANG), np.sin(ANG)], axis=1)
    seen = jitter - basis @ np.linalg.lstsq(basis, jitter, rcond=None)[0]
    assert np.allclose(err, -seen, atol=0.03)
    cog = rot.center_of_gravity(fixed)[:, 0]
    fit = rot.cog_sine(ANG, *rot.fit_cog_sine(fixed[:, 0, :], ANG)[:3])
    assert np.abs(cog - fit).max() < 0.05
    with pytest.raises(ValueError, match="no detector row"):
        rot.correct_rotation_axis(shaken, ANG, max_error=1e-6)


# ---- calibration ------------------------------------------------------------
PHANTOM = np.zeros((20, 20, 10), np.float32)
PHANTOM[4:9, 11:17, 2:8] = 1.0
PHANTOM[12:16, 5:9, 3:9] = 2.0


def test_forward_model_matches_vir_proj():
    ang = np.linspace(0, 2*np.pi, 8, endpoint=False) + 0.3
    sino = cal.par_fp_misaligned(PHANTOM, ang)
    assert sino.shape == (8, 10, 20)
    ref = rd.rd_fp_par_2d(PHANTOM[:, :, 5], 1.5*np.pi - ang, 20,
                          joseph=True)
    assert np.abs(sino[:, 5, :] - ref).max() < 0.05*ref.max()


def test_forward_model_shift_and_volume():
    ang = np.array([0.0, 1.0])
    base = cal.par_fp_misaligned(PHANTOM, ang)
    moved = cal.par_fp_misaligned(PHANTOM, ang, ax_shift=(0.0, 0.0, 2.0))
    assert np.allclose(moved[:, 2:, :], base[:, :-2, :], atol=1e-5)
    vol = cal.misaligned_volume(PHANTOM, 0.0)
    assert np.allclose(vol, PHANTOM)


def test_detector_tilt_shift_round_trip():
    iv, iu = np.mgrid[0:20, 0:24]
    view = np.sin(iu/4.0) + np.cos(iv/5.0)        # smooth: survives two
    sino = np.stack([view*(1 + 0.1*k) for k in range(6)])   # resamplings
    ang = np.linspace(0, np.pi, 6, endpoint=False)
    tilted = cal.tilt_shift_detector(sino, 0.04, 1.2)
    back = cal.correct_detector_view(tilted, ang, ang[3], 0.04, 1.2)
    inner = (slice(5, -5), slice(5, -5))
    # two linear resamplings: 0.6 % of the range
    assert np.allclose(back[inner], sino[3][inner], atol=0.05)


def test_corrections_are_identity_at_zero():
    sino = RNG.random((5, 9, 12))
    ang = np.linspace(0, 2*np.pi, 5, endpoint=False)
    assert np.allclose(cal.correct_misalignment(sino, ang), sino)
    assert np.allclose(cal.correct_detector_view(sino, ang, ang[2], 0, 0),
                       sino[2])
    assert np.allclose(cal.correct_precession_view(sino, ang, ang[2], 0, 0,
                                                   (0, 4.0, 5.5)), sino[2])
    assert np.allclose(cal.misalignment_matrix(sino.shape, 0.0), np.eye(4))


def test_matrices_are_in_v_u_frame():
    T, R = cal.detector_matrices(0.0, 2.0, (0, 5, 5))
    assert np.allclose(T[:3, 3], (0, 0, 2))          # shift along u
    S, _ = cal.precession_matrices(np.pi/2, 0.3, 0.0, (0, 5, 5))
    assert S[1, 1] != 1.0 and S[2, 2] == 1.0         # rows (v) scaled


def test_conjugate_pairs_match_only_when_aligned():
    pitch, na_rot, nv = 0.5, 32, 10
    na = 3*na_rot
    ang = np.linspace(0, 2*np.pi*na/na_rot, na, endpoint=False)
    z_rows = cal._z_arr(ang, pitch, nv)[0]
    vol = np.zeros((20, 20, 30), np.float32)
    vol[5:9, 11:16, 8:22] = 1.0
    vol[12:15, 4:8, 10:20] = 1.5
    sino = cal.par_fp_misaligned(vol, ang, z_arr=-z_rows)[:, 10:20, :]
    rows = np.arange(2, 6)
    good = cal.helical_conjugate_pairs(sino, ang, pitch, v_int=rows)
    bad = cal.helical_conjugate_pairs(sino, ang, pitch, ax_shift=1.0,
                                      v_int=rows)
    core = (slice(na_rot//2, na - na_rot//2),)
    assert cal.conjugate_rmse(good[core]) < 0.2*cal.conjugate_rmse(bad[core])
    assert (cal.conjugate_mismatch(good[core])
            < cal.conjugate_mismatch(bad[core]))
    cost = cal.calib_grid_search(sino, na_rot, pitch, [-1.0, 0.0, 1.0],
                                 v_int=rows)
    assert cost.shape == (1, 1, 3, 1, 1, 1, 1, 1, 1)
    assert cost[0, 0, :, 0, 0, 0, 0, 0, 0].argmin() == 1
    assert cal.conjugate_cost((na_rot, pitch, 0.0, 0, 0, 0, 0, 0, 0), sino,
                              rows) >= 0


def test_parallel_pairs_shape():
    sino = RNG.random((40, 8, 12))
    ang = np.linspace(0, 5*np.pi, 40, endpoint=False)
    assert cal.helical_parallel_pairs(sino, ang, 1.0).shape == (40, 12, 2)


# ---- helical ----------------------------------------------------------------
def _linear_axial(na, nv, nu):
    """Axial sinogram whose values are linear in view, row and u."""
    ia, iv, iu = np.meshgrid(np.arange(na), np.arange(nv), np.arange(nu),
                             indexing='ij')
    return (ia + 10.0*iu + 100.0*iv).astype(np.float32)


def test_axial_to_helical_and_back_is_exact_for_linear_rows():
    na_rot, nu, nv_axl, nv = 16, 5, 40, 8
    pitch = 1.0
    na = 3*na_rot
    scan = Scan(na=na, coverage=2*np.pi*na/na_rot, pitch=pitch,
                collimation=nv)
    sino_axl = _linear_axial(na_rot, nv_axl, nu)
    z_axl = scan.z_arr + (nv_axl - nv)/2
    sino_hel = hel.axial_to_helical(sino_axl, nv, scan.ang_arr, na_rot,
                                    pitch, z_axl)
    assert np.allclose(sino_hel[:, 0, :], sino_axl[np.arange(na) % na_rot,
                                                   0, :] + 100*z_axl[:, None])
    # default z_arr is the same helix
    assert np.allclose(hel.axial_to_helical(sino_axl, nv, scan.ang_arr,
                                            na_rot, pitch), sino_hel)

    ang_axl = scan.ang_arr[:na_rot]
    z_int = np.array([-3.0, 0.25, 2.5])
    nxt, prv = hel.helical_to_axial(sino_hel, scan, ang_axl, z_int)
    ref = (sino_axl[:, 0, :][:, None, :]
           + 100*(z_int + (nv_axl - 1)/2)[:, None])
    assert np.allclose(nxt, ref) and np.allclose(prv, ref)

    out = hel.helical_to_axial_conj(sino_hel, scan, ang_axl, z_int)
    assert len(out) == 4 and all(o.shape == (na_rot, 3, nu) for o in out)


def test_helical_to_helical_and_subset():
    na_rot, nu, nv = 16, 5, 8
    na = 4*na_rot
    scan = Scan(na=na, coverage=2*np.pi*na/na_rot, pitch=1.0,
                collimation=nv)
    sino_axl = _linear_axial(na_rot, 60, nu)
    sino_hel = hel.axial_to_helical(sino_axl, nv, scan.ang_arr, na_rot, 1.0)
    scan_int = Scan(na=na_rot, coverage=2*np.pi, pitch=0.5, collimation=nv)
    nxt, prv = hel.helical_to_helical(sino_hel, scan, scan_int, 4)
    assert nxt.shape == (na_rot, 4, nu)
    assert np.allclose(np.diff(nxt, axis=1), 100.0)

    sub, scan_sub = hel.helical_subset(sino_hel, scan, [-1.0, 1.0])
    assert 0 < sub.shape[0] < na and scan_sub.na == sub.shape[0]
    assert scan.na == na                       # the original is untouched
    # every view whose rows reach the slices is kept, plus a margin of one
    # row spacing below and one view above (as before)
    reach = (scan.z_arr + 3.5 >= -1.0) & (scan.z_arr - 3.5 <= 1.0)
    i0 = np.searchsorted(scan.z_arr, scan_sub.z_arr[0])
    kept = np.zeros(na, bool)
    kept[i0:i0 + sub.shape[0]] = True
    n_margin = int(np.ceil(1.0/scan.dz)) + 1
    assert np.all(kept[reach]) and kept.sum() <= reach.sum() + n_margin
    assert np.array_equal(sub, sino_hel[kept])
