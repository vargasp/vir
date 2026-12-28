"""
Resampling between axial (circular) and helical sinograms.

Variables
---------
Stems and affixes follow the package variable library (sino, ang_arr, na,
nu, nv, v_arr, z_arr, pitch). Symbols used only here:

    scan              vir.acq.Scan   helical acquisition: ang_arr, z_arr
                                     and interp_z
    z_int             (n_z,)    slice positions to resample [rows, or
                                the units of scan.z_arr]
    na_rot            float     views per rotation
    sino_next, sino_prev        resampled from the views at or after, and
                                at or before, each angle

Conventions
-----------
Sinograms are (na, nv, nu). Row positions v_arr default to
vir.censpace(nv), i.e. rows of unit height centred on the source z, so
z_int and scan.z_arr are in rows. Each output slice is a linear
interpolation between the two acquired rows around it, from the rotation
whose rows are closest (Scan.interp_z); where no row lies on one side the
result is NaN. Axial sinograms cover 2*pi evenly and are periodic in
angle.
"""

import copy

import numpy as np
from scipy.ndimage import map_coordinates

from vir.core import censpace
from vir.sino.calibration import par_fp_misaligned


def par_fp_helical(img, ang_arr, z_arr):
    """
    Return the parallel-beam sinogram of a volume moving along z (a
    helical scan), by resampling.

    Parameters
    ----------
    img : (nx, ny, nz) array_like
        Volume.
    ang_arr : (na,) array_like
        View angles [rad], convention of
        vir.sino.calibration.par_fp_misaligned.
    z_arr : (na,) array_like
        Shift of the volume along z at each view [voxels].

    Returns
    -------
    sino : (na, nz, nx) ndarray
        Sinogram (float32): v is z, u is x.
    """
    return par_fp_misaligned(img, ang_arr, z_arr=z_arr)


def axial_to_helical(sino_axl, nv_hel, ang_arr, na_rot, pitch, z_arr=None):
    """
    Return a helical sinogram sampled from an axial one.

    Parameters
    ----------
    sino_axl : (na_axl, nv_axl, nu) array_like
        Axial sinogram, na_axl views evenly over [0, 2*pi).
    nv_hel : int
        Detector rows of the helical sinogram.
    ang_arr : (na,) array_like
        Helical view angles [rad].
    na_rot : float
        Helical views per rotation (sets the default z_arr).
    pitch : float
        Helical pitch (sets the default z_arr).
    z_arr : (na,) array_like, optional
        Row offset of each helical view in the axial sinogram [rows].
        Default: steps of pitch*nv_hel/na_rot, centred on the axial
        rows.

    Returns
    -------
    sino_hel : (na, nv_hel, nu) ndarray
        Helical sinogram (float32); 0 outside the axial rows.
    """
    sino_axl = np.asarray(sino_axl, dtype=np.float32)
    ang_arr = np.asarray(ang_arr, dtype=float)
    na_axl, nv_axl, nu = sino_axl.shape
    if z_arr is None:
        z_arr = censpace(ang_arr.size, pitch*nv_hel/na_rot,
                         nv_axl/2 - nv_hel/2)

    # Periodic in angle: view na_axl is view 0
    sino_ext = np.concatenate([sino_axl, sino_axl[:1]], axis=0)
    iv_g, iu_g = np.mgrid[0:nv_hel, 0:nu].astype(float)
    ia_g = np.empty_like(iu_g)
    sino_hel = np.zeros((ang_arr.size, nv_hel, nu), dtype=np.float32)
    for ia, (ang, z) in enumerate(zip(ang_arr, z_arr)):
        ia_g[:] = (ang % (2*np.pi))/(2*np.pi)*na_axl
        sino_hel[ia] = map_coordinates(sino_ext, (ia_g, iv_g + z, iu_g),
                                       order=1, mode='constant', cval=0.0)
    return sino_hel


def _interp_rows(sino, ia, iv, dz):
    """
    Interpolate between the rows below ([:, 0]) and above ([:, 1]) each
    slice; ia, iv, dz are (n_z, 2) from Scan.interp_z. Returns (n_z, nu).
    """
    dz_span = dz[:, 1] - dz[:, 0]
    with np.errstate(invalid='ignore', divide='ignore'):
        w0 = np.where(dz_span == 0, 0.5, (dz_span + dz[:, 0])/dz_span)
        w1 = np.where(dz_span == 0, 0.5, (dz_span - dz[:, 1])/dz_span)
        out = (sino[ia[:, 0], iv[:, 0], :]*w0[:, None]
               + sino[ia[:, 1], iv[:, 1], :]*w1[:, None])
    return out


def _to_axial(sino, scan, ang, z_int, v_arr):
    """Return (sino_next, sino_prev) slices at one angle, (n_z, nu)."""
    ia_n, _, iv_n, dz_n, ia_p, _, iv_p, dz_p = scan.interp_z(z_int, ang,
                                                             v_arr)
    return (_interp_rows(sino, ia_n, iv_n, dz_n),
            _interp_rows(sino, ia_p, iv_p, dz_p))


def _row_positions(nv, v_arr):
    """Return v_arr, defaulting to unit rows centred on 0."""
    return censpace(nv) if v_arr is None else np.asarray(v_arr, dtype=float)


def helical_to_axial(sino_hel, scan, ang_arr, z_int, v_arr=None):
    """
    Return axial sinograms of slices of a helical scan.

    Parameters
    ----------
    sino_hel : (na, nv, nu) array_like
        Helical sinogram.
    scan : vir.acq.Scan
        The helical acquisition.
    ang_arr : (na_axl,) array_like
        Angles of the axial sinogram [rad].
    z_int : (n_z,) array_like
        Slice positions [units of scan.z_arr].
    v_arr : (nv,) array_like, optional
        Row positions relative to the source z. Default is
        vir.censpace(nv).

    Returns
    -------
    sino_next, sino_prev : (na_axl, n_z, nu) ndarray
        From the views at or after, and at or before, each angle
        (float32).
    """
    sino_hel = np.asarray(sino_hel)
    v_arr = _row_positions(sino_hel.shape[1], v_arr)
    z_int = np.atleast_1d(np.asarray(z_int, dtype=float))
    ang_arr = np.atleast_1d(np.asarray(ang_arr, dtype=float))
    shape = (ang_arr.size, z_int.size, sino_hel.shape[2])
    sino_next = np.zeros(shape, dtype=np.float32)
    sino_prev = np.zeros(shape, dtype=np.float32)
    for ia, ang in enumerate(ang_arr):
        sino_next[ia], sino_prev[ia] = _to_axial(sino_hel, scan, ang, z_int,
                                                 v_arr)
    return sino_next, sino_prev


def helical_to_axial_conj(sino_hel, scan, ang_arr, z_int, v_arr=None):
    """
    Return axial sinograms of slices of a helical scan from the views at
    each angle and from the conjugate views half a rotation later.

    Parameters
    ----------
    sino_hel, scan, ang_arr, z_int, v_arr :
        As in helical_to_axial.

    Returns
    -------
    sino_next, sino_prev : (na_axl, n_z, nu) ndarray
        As in helical_to_axial.
    sino_next_conj, sino_prev_conj : (na_axl, n_z, nu) ndarray
        The same from the views at angle + pi, with u reversed so they
        line up with the first two.
    """
    sino_hel = np.asarray(sino_hel)
    v_arr = _row_positions(sino_hel.shape[1], v_arr)
    z_int = np.atleast_1d(np.asarray(z_int, dtype=float))
    ang_arr = np.atleast_1d(np.asarray(ang_arr, dtype=float))
    shape = (ang_arr.size, z_int.size, sino_hel.shape[2])
    out = [np.zeros(shape, dtype=np.float32) for _ in range(4)]
    for ia, ang in enumerate(ang_arr):
        out[0][ia], out[1][ia] = _to_axial(sino_hel, scan, ang, z_int,
                                           v_arr)
        out[2][ia], out[3][ia] = _to_axial(sino_hel, scan, ang + np.pi,
                                           z_int, v_arr)
    return out[0], out[1], out[2][:, :, ::-1], out[3][:, :, ::-1]


def helical_to_helical(sino_hel, scan, scan_int, nv_int, v_arr=None):
    """
    Return a helical sinogram resampled onto another helical acquisition.

    Parameters
    ----------
    sino_hel : (na, nv, nu) array_like
        Acquired helical sinogram.
    scan : vir.acq.Scan
        The acquisition.
    scan_int : vir.acq.Scan
        The acquisition to resample onto (its ang_arr and z_arr).
    nv_int : int
        Rows of the resampled detector, unit spacing centred on each
        z_arr value.
    v_arr : (nv,) array_like, optional
        Row positions of the acquired detector. Default is
        vir.censpace(nv).

    Returns
    -------
    sino_next, sino_prev : (scan_int.na, nv_int, nu) ndarray
        As in helical_to_axial (float32).
    """
    sino_hel = np.asarray(sino_hel)
    v_arr = _row_positions(sino_hel.shape[1], v_arr)
    shape = (scan_int.na, nv_int, sino_hel.shape[2])
    sino_next = np.zeros(shape, dtype=np.float32)
    sino_prev = np.zeros(shape, dtype=np.float32)
    for ia, (ang, z) in enumerate(zip(scan_int.ang_arr, scan_int.z_arr)):
        z_rows = censpace(nv_int, 1.0, z)
        sino_next[ia], sino_prev[ia] = _to_axial(sino_hel, scan, ang, z_rows,
                                                 v_arr)
    return sino_next, sino_prev


def helical_subset(sino_hel, scan, z_int, v_arr=None):
    """
    Return the views of a helical scan that reach the given slices, and a
    copy of the scan with just those views.

    Parameters
    ----------
    sino_hel : (na, nv, nu) array_like
        Helical sinogram.
    scan : vir.acq.Scan
        The acquisition; it is not modified.
    z_int : float or array_like
        Slice positions [units of scan.z_arr].
    v_arr : (nv,) array_like, optional
        Row positions. Default is vir.censpace(nv).

    Returns
    -------
    sino_sub : (na_sub, nv, nu) ndarray
        The views whose rows come within one row spacing of the slices.
    scan_sub : vir.acq.Scan
        scan with ang_arr and z_arr cut to those views.
    """
    sino_hel = np.asarray(sino_hel)
    v_arr = _row_positions(sino_hel.shape[1], v_arr)
    z_int = np.atleast_1d(np.asarray(z_int, dtype=float))
    dv = abs(v_arr[1] - v_arr[0]) if v_arr.size > 1 else 1.0
    ia0 = np.searchsorted(scan.z_arr + v_arr.max(), z_int.min() - dv,
                          side='right')
    ia1 = np.searchsorted(scan.z_arr + v_arr.min(), z_int.max()) + 1
    scan_sub = copy.deepcopy(scan)
    scan_sub.update_angles(scan.ang_arr[ia0:ia1], z_arr=scan.z_arr[ia0:ia1])
    return sino_hel[ia0:ia1], scan_sub
