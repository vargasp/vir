"""
Misalignment calibration for parallel-beam (and helical) scans: a forward
model that projects a volume through a misaligned rotation axis, and
corrections that resample sinograms to undo rotation-axis shift and
tilt, axis precession and detector tilt. Helical conjugate views (half a
rotation apart) are resampled in pairs so a cost function can compare
them while the parameters are varied.

Variables
---------
Stems and affixes follow the package variable library (sino, img, ang_arr,
na, nu, nv, pitch, pt_c). Symbols used only here:

    ax_shift          float     rotation-axis shift along u [bins]
    ax_tilt           float     rotation-axis tilt in the detector plane
                                [rad]
    ax_z              float     row about which the axis tilts, relative
                                to the detector centre row [rows]
    prec_phi          float     precession cone half-angle [rad]
    prec_theta        float     precession phase [rad]
    prec_z            float     row of the precession centre, relative to
                                the detector centre row [rows]
    det_shift         float     detector shift along u [bins]
    det_tilt          float     detector tilt in its own plane [rad]
    v_int             (n_int,)  detector rows to resample [rows]
    pairs             (..., 2)  conjugate views resampled side by side
    na_rot            float     views per rotation

Conventions
-----------
Sinograms are (na, nu, nv), positions are array indices, and the
detector centre is at (nu/2 - 0.5, nv/2 - 0.5). Helical travel per view
is pitch*nv*d_ang/(2*pi) rows, centred on the middle view.

Every function gives the same result as the function it replaces, applied
to the old (na, nv, nu) layout, with the same parameter values: the
transforms are built in that (view, row, col) index frame and then
converted with the axis swap P (u <-> v). Stored calibration values carry
over unchanged. Matrices and centres returned or taken by the public
functions are in the (view, u, v) frame.

par_fp_misaligned projects along y onto (u, v) = (x, z) and keeps the
view angle of the old forward model, so calibrations made with it stay
valid. Its view ang is the vir.proj angle 3*pi/2 - ang (same u).
"""

from itertools import product

import numpy as np
from scipy.ndimage import convolve

from vir.affine import (index_coords, resample, rotation_matrix,
                        scale_matrix, translation_matrix)
from vir.core import censpace

# Swaps the u and v index axes of a homogeneous (view, ., ., 1) vector
P_SWAP = np.array([[1.0, 0.0, 0.0, 0.0],
                   [0.0, 0.0, 1.0, 0.0],
                   [0.0, 1.0, 0.0, 0.0],
                   [0.0, 0.0, 0.0, 1.0]])

# 26-neighbour Laplacian used by conjugate_mismatch
_LAPLACE_26 = -np.ones((3, 3, 3))
_LAPLACE_26[1, 1, 1] = 26.0


def _swap(M):
    """Convert a matrix between the (view, row, col) and (view, u, v)
    index frames."""
    return P_SWAP @ M @ P_SWAP


def _det_center(nu, nv):
    """Return the detector centre (0, row, col) in the old frame."""
    return np.array((0.0, nv/2.0 - 0.5, nu/2.0 - 0.5))


def _det_old(r, x, pt_old):
    """Detector shift and tilt, old frame (see detector_matrices)."""
    T = translation_matrix((0.0, 0.0, x))
    R = rotation_matrix((r, 0.0, 0.0), pt_c=pt_old)
    return T, R


def _prec_old(ang, phi, theta, pt_old):
    """Precession scale and rotation, old frame."""
    r = phi*np.cos(ang + theta)
    z = np.sin(np.pi/2 - phi)
    h_xy = np.cos(np.pi/2 - phi)
    x = np.cos(ang + theta)*h_xy
    s = np.sqrt(x**2 + z**2)
    S = scale_matrix((1.0, 1.0/s, 1.0))
    R = rotation_matrix((r, 0.0, 0.0), pt_c=pt_old)
    return S, R


def _z_arr(ang_arr, pitch, nv):
    """Return the helical z of each view [rows], centred on 0, and dz."""
    na = ang_arr.size
    d_ang = (ang_arr[-1] - ang_arr[0])/(na - 1)
    dz = pitch*nv*d_ang/(2.0*np.pi)
    return censpace(na, dz), dz


# ----------------------------------------------------------------------------
# Transform matrices, (view, u, v) frame
# ----------------------------------------------------------------------------
def detector_matrices(r, x, pt_c):
    """
    Return the matrices that shift a detector along u and tilt it.

    Parameters
    ----------
    r : float
        Tilt in the detector plane [rad].
    x : float
        Shift along u [bins].
    pt_c : (3,) array_like
        Centre of the tilt (view, u, v) [index].

    Returns
    -------
    T, R : (4, 4) ndarray
        Translation and rotation, homogeneous, (view, u, v) frame.
    """
    pt_c = np.asarray(pt_c, dtype=float)
    T, R = _det_old(r, x, pt_c[[0, 2, 1]])
    return _swap(T), _swap(R)


def precession_matrices(ang, phi, theta, pt_c):
    """
    Return the matrices that model rotation-axis precession at one view.

    The axis precesses on a cone of half-angle phi: at view angle ang the
    projected axis tilts by phi*cos(ang + theta) and the rows are scaled
    by 1/s, s = sqrt(cos^2(phi) + (sin(phi)*cos(ang + theta))^2) (the
    scaling is about row 0).

    Parameters
    ----------
    ang : float
        View angle [rad].
    phi, theta : float
        Precession half-angle and phase [rad].
    pt_c : (3,) array_like
        Centre of the tilt (view, u, v) [index].

    Returns
    -------
    S, R : (4, 4) ndarray
        Scaling and rotation, homogeneous, (view, u, v) frame.
    """
    pt_c = np.asarray(pt_c, dtype=float)
    S, R = _prec_old(ang, phi, theta, pt_c[[0, 2, 1]])
    return _swap(S), _swap(R)


def misalignment_matrix(sino_shape, z, ax_shift=0.0, ax_tilt=0.0, ax_z=0.0,
                        det_shift=0.0, det_tilt=0.0):
    """
    Return the inverse transform of rotation-axis and detector
    misalignment for a view at helical position z.

    Parameters
    ----------
    sino_shape : (na, nu, nv) tuple of int
        Sinogram shape.
    z : float
        Helical position of the view [rows].
    ax_shift, ax_tilt, ax_z, det_shift, det_tilt : float, optional
        Misalignment (see the module notes). Default is 0.

    Returns
    -------
    M : (4, 4) ndarray
        Matrix that maps corrected (view, u, v) indices to measured ones.
    """
    _, nu, nv = sino_shape
    pt_z = _det_center(nu, nv)
    pt_z[1] += ax_z - z
    T_z, R_z = _det_old(ax_tilt, -ax_shift, pt_z)
    T_d, R_d = _det_old(det_tilt, det_shift, _det_center(nu, nv))
    return _swap(np.linalg.inv(T_d @ R_d @ T_z @ R_z))


# ----------------------------------------------------------------------------
# Forward model
# ----------------------------------------------------------------------------
def _fp_coords(shape, ang, shift, tilt, tilt_z, prec, prec_z):
    """Return the resampling coordinates of the volume at one view."""
    pt_a = np.array(shape)/2.0 - 0.5
    pt_a[2] += prec_z
    pt_t = np.array(shape)/2.0 - 0.5
    pt_t[2] += tilt_z
    T = translation_matrix(-np.asarray(shift, dtype=float))
    R_t = rotation_matrix((-tilt[0], tilt[1], 0.0), pt_c=pt_t, seq='XYZ')
    R_a = rotation_matrix((-prec[0], prec[1], -ang), pt_c=pt_a, seq='XYZ')
    coords = index_coords(shape, homogeneous=True)
    return np.round(R_a @ R_t @ T @ coords, 6)


def misaligned_volume(img, ang, ax_shift=(0.0, 0.0, 0.0),
                      ax_tilt=(0.0, 0.0), ax_z=0.0, prec_tilt=(0.0, 0.0),
                      prec_z=0.0):
    """
    Return a volume as par_fp_misaligned sees it at one view, before
    summing along y.

    Parameters
    ----------
    img : (nx, ny, nz) array_like
        Volume.
    ang : float
        View angle [rad].
    ax_shift, ax_tilt, ax_z, prec_tilt, prec_z : optional
        As in par_fp_misaligned.

    Returns
    -------
    vol : (nx, ny, nz) ndarray
        Resampled volume.
    """
    img = np.asarray(img)
    coords = _fp_coords(img.shape, ang, ax_shift, ax_tilt, ax_z, prec_tilt,
                        prec_z)
    return resample(img, coords)


def par_fp_misaligned(img, ang_arr, ax_shift=(0.0, 0.0, 0.0),
                      ax_tilt=(0.0, 0.0), ax_z=0.0, prec_tilt=(0.0, 0.0),
                      prec_z=0.0, z_arr=None):
    """
    Return the parallel-beam sinogram of a volume rotating about a
    misaligned axis (resampling model, unit voxels).

    Parameters
    ----------
    img : (nx, ny, nz) array_like
        Volume; it rotates counter-clockwise in xy, viewed from +z.
    ang_arr : (na,) array_like
        View angles [rad]; ang is the vir.proj angle 3*pi/2 - ang.
    ax_shift : (3,) array_like, optional
        Shift of the rotation axis in (x, y, z) [voxels]; y has no effect
        in parallel beam. Default is 0.
    ax_tilt : (2,) array_like, optional
        Tilt of the axis in the yz and xz planes [rad], counter-clockwise
        positive. Default is 0.
    ax_z : float, optional
        z of the tilt centre relative to the volume centre [voxels].
    prec_tilt : (2,) array_like, optional
        Precession tilt in the yz and xz planes [rad]. Default is 0.
    prec_z : float, optional
        z of the precession centre relative to the volume centre [voxels].
    z_arr : (na,) array_like, optional
        Extra axis shift in z per view, for helical scans [voxels].

    Returns
    -------
    sino : (na, nx, nz) ndarray
        Sinogram (float32): u is x, v is z.
    """
    img = np.asarray(img)
    ang_arr = np.atleast_1d(np.asarray(ang_arr, dtype=float))
    shift = np.asarray(ax_shift, dtype=float)
    nx, _, nz = img.shape
    sino = np.zeros((ang_arr.size, nx, nz), dtype=np.float32)
    for ia, ang in enumerate(ang_arr):
        shift_i = shift.copy()
        if z_arr is not None:
            shift_i[2] += z_arr[ia]
        coords = _fp_coords(img.shape, ang, shift_i, ax_tilt, ax_z,
                            prec_tilt, prec_z)
        sino[ia] = resample(img, coords).sum(axis=1)
    return sino


# ----------------------------------------------------------------------------
# Corrections
# ----------------------------------------------------------------------------
def tilt_shift_detector(sino, det_tilt, det_shift):
    """
    Return a sinogram with every view tilted and shifted on the detector
    (the effect of a misaligned detector).

    Parameters
    ----------
    sino : (na, nu, nv) array_like
        Sinogram.
    det_tilt : float
        Tilt [rad].
    det_shift : float
        Shift along u [bins].

    Returns
    -------
    sino_t : (na, nu, nv) ndarray
        Resampled sinogram; 0 outside the detector.
    """
    sino = np.asarray(sino)
    na, nu, nv = sino.shape
    T, R = _det_old(det_tilt, det_shift, _det_center(nu, nv))
    coords = index_coords(sino.shape, homogeneous=True)
    M = _swap(np.linalg.inv(R @ T))
    return resample(sino, np.round(M @ coords, 6))


def _view_coords(nu, nv, ia):
    """Return homogeneous (1, nu, nv) coordinates at fractional view ia."""
    coords = index_coords((1, nu, nv), homogeneous=True)
    coords[:, :, 0, :] = ia
    return coords


def correct_detector_view(sino, ang_arr, ang, det_tilt, det_shift):
    """
    Return one view, interpolated at an angle, with detector tilt and
    shift removed.

    Parameters
    ----------
    sino : (na, nu, nv) array_like
        Sinogram.
    ang_arr : (na,) array_like
        View angles [rad], increasing.
    ang : float
        Angle of the view [rad]; views are interpolated linearly.
    det_tilt, det_shift : float
        Detector tilt [rad] and shift along u [bins] to remove.

    Returns
    -------
    view : (nu, nv) ndarray
        Corrected view.
    """
    sino = np.asarray(sino)
    na, nu, nv = sino.shape
    coords = _view_coords(nu, nv, np.interp(ang, ang_arr, np.arange(na)))
    T, R = _det_old(-det_tilt, -det_shift, _det_center(nu, nv))
    M = _swap(np.linalg.inv(T @ R))
    return np.squeeze(resample(sino, M @ coords), axis=0)


def correct_precession_view(sino, ang_arr, ang, prec_phi, prec_theta, pt_c):
    """
    Return one view, interpolated at an angle, with precession removed.

    Parameters
    ----------
    sino : (na, nu, nv) array_like
        Sinogram.
    ang_arr : (na,) array_like
        View angles [rad], increasing.
    ang : float
        Angle of the view [rad].
    prec_phi, prec_theta : float
        Precession half-angle and phase [rad].
    pt_c : (3,) array_like
        Precession centre (view, u, v) [index]. The old function took
        (view, row, col).

    Returns
    -------
    view : (nu, nv) ndarray
        Corrected view.
    """
    sino = np.asarray(sino)
    na, nu, nv = sino.shape
    coords = _view_coords(nu, nv, np.interp(ang, ang_arr, np.arange(na)))
    pt_c = np.asarray(pt_c, dtype=float)
    S, R = _prec_old(ang, prec_phi, prec_theta, pt_c[[0, 2, 1]])
    M = _swap(np.linalg.inv(S @ R))
    return np.squeeze(resample(sino, M @ coords), axis=0)


def correct_misalignment(sino, ang_arr, ax_shift=0.0, ax_tilt=0.0, ax_z=0.0,
                         prec_phi=0.0, prec_theta=0.0, prec_z=0.0,
                         det_shift=0.0, det_tilt=0.0, pitch=0.0):
    """
    Return a sinogram with rotation-axis, precession and detector
    misalignment removed, view by view.

    Parameters
    ----------
    sino : (na, nu, nv) array_like
        Sinogram; it is not modified.
    ang_arr : (na,) array_like
        View angles [rad], evenly spaced.
    ax_shift, ax_tilt, ax_z, prec_phi, prec_theta, prec_z, det_shift, \
det_tilt : float, optional
        Misalignment (see the module notes). Default is 0.
    pitch : float, optional
        Helical pitch; the tilt centres follow the helix. Default is 0.

    Returns
    -------
    sino_c : (na, nu, nv) ndarray
        Corrected sinogram.
    """
    sino = np.asarray(sino)
    ang_arr = np.asarray(ang_arr, dtype=float)
    na, nu, nv = sino.shape
    pt_d = _det_center(nu, nv)
    T_d, R_d = _det_old(det_tilt, det_shift, pt_d)
    z_arr, _ = _z_arr(ang_arr, pitch, nv)

    out = np.empty_like(sino)
    coords = index_coords((1, nu, nv), homogeneous=True)
    for ia, ang in enumerate(ang_arr):
        coords[:, :, 0, :] = ia
        pt_z = pt_d.copy()
        pt_z[1] += ax_z - z_arr[ia]
        T_z, R_z = _det_old(ax_tilt, -ax_shift, pt_z)
        pt_a = pt_d.copy()
        pt_a[1] += prec_z - z_arr[ia]
        S_a, R_a = _prec_old(ang, prec_phi, prec_theta, pt_a)
        M = _swap(np.linalg.inv(T_d @ R_d @ S_a @ R_a @ T_z @ R_z))
        out[ia] = np.squeeze(resample(sino, M @ coords), axis=0)
    return out


# ----------------------------------------------------------------------------
# Conjugate pairs and cost functions
# ----------------------------------------------------------------------------
def helical_conjugate_pairs(sino, ang_arr, pitch, ax_shift=0.0, ax_tilt=0.0,
                            ax_z=0.0, prec_phi=0.0, prec_theta=0.0,
                            prec_z=0.0, det_tilt=0.0, v_int=0, crop=None):
    """
    Return each view of a helical sinogram beside its conjugate view (half
    a rotation earlier, u reversed), both corrected for misalignment and
    resampled at the same rows. Matching pairs mean good parameters.

    Parameters
    ----------
    sino : (na, nu, nv) array_like
        Helical parallel-beam sinogram.
    ang_arr : (na,) array_like
        View angles [rad], evenly spaced over more than one rotation.
    pitch : float
        Helical pitch.
    ax_shift, ax_tilt, ax_z, prec_phi, prec_theta, prec_z, det_tilt : \
float, optional
        Misalignment (see the module notes). Default is 0.
    v_int : int or (n_int,) array_like, optional
        Rows to resample [rows]; the conjugate view is read pitch*nv/2
        rows higher. Default is row 0.
    crop : (4,) tuple of int, optional
        (ia0, ia1, iu0, iu1): keep views ia0:ia1 and bins iu0:iu1.

    Returns
    -------
    pairs : (na, nu, n_int, 2) ndarray
        [..., 0] the view, [..., 1] its conjugate.
    """
    sino = np.asarray(sino)
    ang_arr = np.asarray(ang_arr, dtype=float)
    na, nu, nv = sino.shape
    na_rot = np.interp(2*np.pi, ang_arr, np.arange(na))
    v_int = np.atleast_1d(np.asarray(v_int, dtype=float))
    dz_conj = pitch*nv/2.0

    pt_d = _det_center(nu, nv)
    _, R_d = _det_old(det_tilt, 0.0, pt_d)
    z_arr, _ = _z_arr(ang_arr, pitch, nv)

    coords = [index_coords((1, nu, v_int.size), homogeneous=True)
              for _ in range(2)]
    coords[0][:, :, 2, :] = v_int
    coords[1][:, :, 2, :] = v_int + dz_conj

    pairs = np.zeros((na, nu, v_int.size, 2))
    for ia, ang in enumerate(ang_arr):
        coords[0][:, :, 0, :] = ia
        coords[1][:, :, 0, :] = ia - na_rot/2.0
        for k, (z, ang_k) in enumerate(((z_arr[ia], ang),
                                        (z_arr[ia] - dz_conj,
                                         ang - np.pi))):
            pt_z = pt_d.copy()
            pt_z[1] += ax_z - z
            T_z, R_z = _det_old(ax_tilt, -ax_shift, pt_z)
            pt_a = pt_d.copy()
            pt_a[1] += prec_z - z
            S_a, R_a = _prec_old(ang_k, prec_phi, prec_theta, pt_a)
            M = _swap(np.linalg.inv(R_d @ S_a @ R_a @ T_z @ R_z))
            view = np.squeeze(resample(sino, M @ coords[k]), axis=0)
            pairs[ia, :, :, k] = view if k == 0 else view[::-1, :]

    if crop is None:
        return pairs
    ia0, ia1, iu0, iu1 = crop
    return pairs[ia0:ia1, iu0:iu1]


def helical_parallel_pairs(sino, ang_arr, pitch, ax_shift=0.0, ax_tilt=0.0,
                           ax_z=0.0, det_tilt=0.0, z=0.0):
    """
    Return a parallel-beam sinogram of one slice of a helical scan, from
    each view and from its conjugate view, corrected for rotation-axis
    and detector misalignment.

    Parameters
    ----------
    sino : (na, nu, nv) array_like
        Helical parallel-beam sinogram.
    ang_arr : (na,) array_like
        View angles [rad], evenly spaced.
    pitch : float
        Helical pitch.
    ax_shift, ax_tilt, ax_z, det_tilt : float, optional
        Misalignment (see the module notes). Default is 0.
    z : float, optional
        Slice position relative to the scan centre [rows]. Default is 0.

    Returns
    -------
    pairs : (na, nu, 2) ndarray
        [..., 0] from the view, [..., 1] from its conjugate (u reversed).
    """
    sino = np.asarray(sino)
    ang_arr = np.asarray(ang_arr, dtype=float)
    na, nu, nv = sino.shape
    na_rot = np.interp(2*np.pi, ang_arr, np.arange(na))
    dz_conj = pitch*nv/2.0
    pt_d = _det_center(nu, nv)
    _, R_d = _det_old(det_tilt, 0.0, pt_d)
    z_arr, _ = _z_arr(ang_arr, pitch, nv)
    row_c = nv/2.0 - 0.5

    coords = index_coords((1, nu, 1), homogeneous=True)
    pairs = np.zeros((na, nu, 2))
    for ia in range(na):
        for k, (ia_k, z_k) in enumerate(((ia, z_arr[ia]),
                                         (ia - na_rot/2.0,
                                          z_arr[ia] - dz_conj))):
            coords[:, :, 0, :] = ia_k
            coords[:, :, 2, :] = row_c + z - z_k
            pt_z = pt_d.copy()
            pt_z[1] += ax_z - z_k
            T_z, R_z = _det_old(ax_tilt, -ax_shift, pt_z)
            M = _swap(np.linalg.inv(R_d @ T_z @ R_z))
            view = resample(sino, M @ coords)[0, :, 0]
            pairs[ia, :, k] = view if k == 0 else view[::-1]
    return pairs


def conjugate_rmse(pairs):
    """Return the RMS difference between the two halves of pairs."""
    pairs = np.asarray(pairs)
    return np.sqrt(np.mean((pairs[..., 0] - pairs[..., 1])**2))


def conjugate_mismatch(pairs):
    """
    Return the RMS of the twice Laplacian-filtered difference of the two
    halves of 3-D pairs, a cost that ignores slowly varying offsets.

    Parameters
    ----------
    pairs : (na, nu, n_int, 2) array_like
        From helical_conjugate_pairs.

    Returns
    -------
    cost : float
    """
    pairs = np.asarray(pairs, dtype=float)
    a = convolve(pairs[..., 0], _LAPLACE_26)
    b = convolve(pairs[..., 1], _LAPLACE_26)
    c = convolve(a - b, _LAPLACE_26)
    return float(np.sqrt(np.sum(c**2)/a.size))


def _angles(na, na_rot):
    """Return na view angles with na_rot views per rotation (float32)."""
    return np.linspace(0, na/na_rot*2*np.pi, na, endpoint=False,
                       dtype=np.float32)


def conjugate_cost(params, sino, v_int=0):
    """
    Return conjugate_rmse of helical_conjugate_pairs for a parameter
    vector, for use with scipy.optimize.minimize.

    Parameters
    ----------
    params : (9,) array_like
        na_rot, pitch, ax_shift, ax_tilt, ax_z, prec_phi, prec_theta,
        prec_z, det_tilt.
    sino : (na, nu, nv) array_like
        Helical sinogram.
    v_int : int or array_like, optional
        Rows to compare. Default is row 0.

    Returns
    -------
    cost : float
    """
    na_rot, pitch, *rest = params
    sino = np.asarray(sino)
    ang_arr = _angles(sino.shape[0], na_rot)
    return conjugate_rmse(helical_conjugate_pairs(sino, ang_arr, pitch,
                                                  *rest, v_int=v_int))


def calib_grid_search(sino, na_rot, pitch, ax_shift=0.0, ax_tilt=0.0,
                      ax_z=0.0, prec_phi=0.0, prec_theta=0.0, prec_z=0.0,
                      det_tilt=0.0, v_int=0):
    """
    Return conjugate_mismatch over a grid of calibration parameters.

    Parameters
    ----------
    sino : (na, nu, nv) array_like
        Helical sinogram.
    na_rot, pitch, ax_shift, ax_tilt, ax_z, prec_phi, prec_theta, prec_z, \
det_tilt : float or array_like
        Values to try; scalars are fixed.
    v_int : int or array_like, optional
        Rows to compare. Default is row 0.

    Returns
    -------
    cost : ndarray
        One axis per parameter, in the order above (length 1 for a fixed
        one); np.unravel_index(cost.argmin(), cost.shape) gives the best.
    """
    sino = np.asarray(sino)
    grids = [np.atleast_1d(g) for g in (na_rot, pitch, ax_shift, ax_tilt,
                                        ax_z, prec_phi, prec_theta, prec_z,
                                        det_tilt)]
    cost = np.empty([g.size for g in grids])
    for idx in product(*(range(g.size) for g in grids)):
        vals = [g[i] for g, i in zip(grids, idx)]
        ang_arr = _angles(sino.shape[0], vals[0])
        pairs = helical_conjugate_pairs(sino, ang_arr, *vals[1:],
                                        v_int=v_int)
        cost[idx] = conjugate_mismatch(pairs)
    return cost
