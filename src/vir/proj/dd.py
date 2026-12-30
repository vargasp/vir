"""
Distance-driven projectors.

For each view the image is swept along its driving axis (x if
|sin| >= |cos|, else y), one row of the orthogonal axis at a time. The
row's pixel boundaries are projected onto the detector and merged with the
bin boundaries, O(n_drv + nu) per row. The path-length weight
|r|/|r_orth| is computed per bin from the actual ray direction and
applied outside the sweep, so the sweep itself is pure geometry.

Geometries: 2-D parallel and fan beam, 3-D circular cone beam, and the
translational line geometry (sources moved along a line and in z, each
detector fixed to its source; wide sources and invalid source parts are
allowed).

Variables
---------
Stems and affixes follow the package variable library and vir.proj.pf.
Symbols used only here:

    img_xrow          (ny, nx) or (ny, nz, nx)   image with x rows
                                                 contiguous
    img_yrow          (nx, ny) or (nx, nz, ny)   image with y rows
                                                 contiguous
    x_drv             bool      x is the driving axis for this view
    n_drv, n_orth     int       voxels along the driving and orthogonal
                                axis
    u_row             (n_drv + 1,)  projected boundaries of one row
    mag_row           (n_drv,)  magnification of each voxel of a row
    upsample          int       voxels per voxel edge for the cone-beam
                                projection (1 = none)
    src_p_arr         (nsrc_p,)  source centres along the line [length]
    src_z_arr         (nsrc_z,)  source centres in z [length]
    wsrc_p, wsrc_z    float     source widths [length] (0: points)
    nsrc_lets         int       sourcelets across a source
    src_lets_mask_p   (nsrc_p, nu, nsrc_lets) bool  valid sourcelet/bin
                                pairs along the line
    src_lets_mask_z   (nsrc_z, nv, nsrc_lets) bool  the same in z
    runs, nrun        valid parts of each source as runs [t0, t1] and
                      their number (src_lets_runs)
    inv_len           1/(total valid source length) per source/bin

Conventions
-----------
As in vir.proj.pf. dd returns bin-averaged line integrals; its back
projection is the exact adjoint of its forward projection.

Line geometry: sources at (DSO, p, z), the gantry source at angle 0;
the detector point (u, v) of a source at (DSO - DSD, p + u, z + v).
Sinograms (nsrc_p, nsrc_z, nv, nu). Slabs of constant x are parallel to
the detector, so one magnification per slab is exact, and the image is
read as img_row = img.transpose(0, 2, 1), rows along y. A wide source is
averaged exactly over its valid part: the shadow of a voxel averaged over
a run of source offsets is a trapezoid (pf.sort4, pf.trap_overlap).
"""

import numpy as np

from vir.proj import pf
from vir.proj.pf import njit, prange


# ----------------------------------------------------------------------------
# Sweeps (bp=False: gather row -> detector, bp=True: scatter detector -> row)
# ----------------------------------------------------------------------------
@njit(fastmath=True, inline='always', cache=True)
def _sweep_1d(row, u_row, u_bnd_arr, det_vec, bp):
    """
    Merge one row with the detector: row (n_drv,) <-> det_vec (nu,).
    u_row (n_drv + 1,) and u_bnd_arr (nu + 1,) are both increasing.
    """
    n_drv = row.size
    nu = u_bnd_arr.size - 1
    # Skip straight to the first overlapping pair
    ip = max(np.searchsorted(u_row, u_bnd_arr[0], side='right') - 1, 0)
    iu = max(np.searchsorted(u_bnd_arr, u_row[0], side='right') - 1, 0)
    while ip < n_drv and iu < nu:
        p_r = u_row[ip + 1]
        u_r = u_bnd_arr[iu + 1]
        ov = min(p_r, u_r) - max(u_row[ip], u_bnd_arr[iu])
        if ov > 0:
            if bp:
                row[ip] += det_vec[iu]*ov
            else:
                det_vec[iu] += row[ip]*ov
        if p_r < u_r:
            ip += 1
        else:
            iu += 1


@njit(fastmath=True, inline='always', cache=True)
def _sweep_cone(row, u_row, mag_row, z_l, z_r, u_bnd_arr, v_bnd_arr,
                det_vu, bp):
    """
    As _sweep_1d, with each voxel spanning [mag*z_l, mag*z_r] in v at its
    own magnification. det_vu has shape (nv, nu).
    """
    n_drv = row.size
    nu = u_bnd_arr.size - 1
    ip = max(np.searchsorted(u_row, u_bnd_arr[0], side='right') - 1, 0)
    iu = max(np.searchsorted(u_bnd_arr, u_row[0], side='right') - 1, 0)

    ip_v = -1                   # voxel whose v range is cached
    v_l = np.float32(0.0)
    v_r = np.float32(0.0)
    iv0 = 0
    iv1 = 0
    while ip < n_drv and iu < nu:
        p_r = u_row[ip + 1]
        u_r = u_bnd_arr[iu + 1]
        ov_u = min(p_r, u_r) - max(u_row[ip], u_bnd_arr[iu])
        if ov_u > 0 and (bp or row[ip] != 0):
            if ip != ip_v:
                v_l = mag_row[ip]*z_l
                v_r = mag_row[ip]*z_r
                iv0, iv1 = pf.bin_range(v_bnd_arr, v_l, v_r)
                ip_v = ip
            for iv in range(iv0, iv1):
                w = ov_u*pf.overlap(v_l, v_r, v_bnd_arr[iv],
                                    v_bnd_arr[iv + 1])
                if bp:
                    row[ip] += det_vu[iv, iu]*w
                else:
                    det_vu[iv, iu] += row[ip]*w
        if p_r < u_r:
            ip += 1
        else:
            iu += 1


# ----------------------------------------------------------------------------
# Per-view geometry
# ----------------------------------------------------------------------------
@njit(fastmath=True, inline='always', cache=True)
def _view_geom(cos_ang, sin_ang, x_bnd_arr, y_bnd_arr, x_arr, y_arr, x_drv):
    """
    Return rotated coordinates of the driving-axis boundaries and the
    orthogonal-axis centres: p = p_drv_bnd[k] + p_orth[io] and
    o = o_drv_bnd[k] + o_orth[io].
    """
    if x_drv:
        return (-sin_ang*x_bnd_arr, cos_ang*y_arr,
                cos_ang*x_bnd_arr, sin_ang*y_arr)
    return (cos_ang*y_bnd_arr, -sin_ang*x_arr,
            sin_ang*y_bnd_arr, cos_ang*x_arr)


@njit(fastmath=True, inline='always', cache=True)
def _project_row(u_row, p_drv_bnd_arr, p_orth, o_drv_bnd_arr, o_orth,
                 DSO, DSD, fan):
    """Fill u_row with the detector u of one row's boundaries."""
    for k in range(p_drv_bnd_arr.size):
        if fan:
            u_row[k] = pf.proj_fan(p_drv_bnd_arr[k] + p_orth,
                                   o_drv_bnd_arr[k] + o_orth, DSO, DSD)
        else:
            u_row[k] = p_drv_bnd_arr[k] + p_orth


# ----------------------------------------------------------------------------
# 2-D parallel and fan beam
# ----------------------------------------------------------------------------
@njit(fastmath=True, cache=True)
def _dd_p_2d(img_xrow, img_yrow, sino, ang_arr, DSO, DSD, du, su, d_pix,
             fan, bp):
    """fp: sino += A img. bp: img_xrow, img_yrow += A^T sino (in place)."""
    ny, nx = img_xrow.shape
    na, nu = sino.shape

    x_bnd_arr = pf.boundspace(nx, d_pix)
    y_bnd_arr = pf.boundspace(ny, d_pix)
    x_arr = pf.censpace(nx, d_pix)
    y_arr = pf.censpace(ny, d_pix)
    u_bnd_arr = pf.det_boundspace(nu, du, su)
    u_arr = pf.det_censpace(nu, du, su)
    v_arr = np.zeros(1, dtype=np.float32)
    scl = d_pix/du

    u_row_buf = np.empty(max(nx, ny) + 1, dtype=np.float32)
    det_vec = np.empty(nu, dtype=np.float32)

    for ia in range(na):
        cos_ang = np.cos(ang_arr[ia])
        sin_ang = np.sin(ang_arr[ia])
        x_drv = abs(sin_ang) >= abs(cos_ang)
        img_rows = img_xrow if x_drv else img_yrow
        n_orth, n_drv = img_rows.shape

        p_drv_bnd_arr, p_orth_arr, o_drv_bnd_arr, o_orth_arr = _view_geom(
            cos_ang, sin_ang, x_bnd_arr, y_bnd_arr, x_arr, y_arr, x_drv)
        w_arr = pf.dd_weight_arr(cos_ang, sin_ang, u_arr, v_arr, DSD, fan,
                                 x_drv)

        for iu in range(nu):
            det_vec[iu] = sino[ia, iu]*w_arr[0, iu]*scl if bp else 0.0

        for io in range(n_orth):
            u_row = u_row_buf[:n_drv + 1]
            _project_row(u_row, p_drv_bnd_arr, p_orth_arr[io],
                         o_drv_bnd_arr, o_orth_arr[io], DSO, DSD, fan)
            row = img_rows[io]
            if u_row[n_drv] < u_row[0]:          # make boundaries increase
                u_row = u_row[::-1]
                row = row[::-1]
            _sweep_1d(row, u_row, u_bnd_arr, det_vec, bp)

        if not bp:
            for iu in range(nu):
                sino[ia, iu] = det_vec[iu]*w_arr[0, iu]*scl


def _rows_2d(img):
    """Return img with x rows contiguous, and with y rows contiguous."""
    return np.ascontiguousarray(img.T), np.ascontiguousarray(img)


def _fp_2d(img, ang_arr, nu, DSO, DSD, du, su, d_pix, fan):
    """Convert inputs and run the 2-D forward kernel."""
    img, ang_arr, du, su, d_pix = pf.as_float32(img, ang_arr, du, su,
                                                d_pix)
    DSO, DSD = np.float64(DSO), np.float64(DSD)
    if fan:
        pf.check_fov(img.shape, d_pix, DSO)
    img_xrow, img_yrow = _rows_2d(img)
    sino = np.zeros((ang_arr.size, nu), dtype=np.float32)
    _dd_p_2d(img_xrow, img_yrow, sino, ang_arr, DSO, DSD, du, su, d_pix,
             fan, False)
    return sino


def _bp_2d(sino, ang_arr, img_shape, DSO, DSD, du, su, d_pix, fan, norm):
    """Convert inputs and run the 2-D back-projection kernel."""
    sino, ang_arr, du, su, d_pix = pf.as_float32(sino, ang_arr, du, su,
                                                 d_pix)
    DSO, DSD = np.float64(DSO), np.float64(DSD)
    if fan:
        pf.check_fov(img_shape, d_pix, DSO)
    nx, ny = img_shape
    img_xrow = np.zeros((ny, nx), dtype=np.float32)
    img_yrow = np.zeros((nx, ny), dtype=np.float32)
    _dd_p_2d(img_xrow, img_yrow, sino, ang_arr, DSO, DSD, du, su, d_pix,
             fan, True)
    img = img_xrow.T + img_yrow
    if norm:
        img *= pf.bp_norm(ang_arr.size, d_pix, du)
    return img


def dd_fp_par_2d(img, ang_arr, nu, du=1.0, su=0.0, d_pix=1.0):
    """
    Return the distance-driven parallel-beam projection of an image.

    Parameters
    ----------
    img : (nx, ny) array_like
        Image, centred on the origin.
    ang_arr : (na,) array_like
        Gantry angles [rad].
    nu : int
        Number of detector bins.
    du : float, optional
        Bin size [length]. Default is 1.
    su : float, optional
        Detector shift [bins]. Default is 0.
    d_pix : float, optional
        Voxel size [length]. Default is 1.

    Returns
    -------
    sino : (na, nu) ndarray
        Bin-averaged line integrals (float32).
    """
    return _fp_2d(img, ang_arr, nu, 1.0, 1.0, du, su, d_pix, False)


def dd_bp_par_2d(sino, ang_arr, img_shape, du=1.0, su=0.0, d_pix=1.0,
                 norm=True):
    """
    Return the distance-driven parallel-beam back projection.

    Parameters
    ----------
    sino : (na, nu) array_like
        Sinogram.
    ang_arr : (na,) array_like
        Gantry angles [rad].
    img_shape : (nx, ny) tuple of int
        Image shape.
    du, su, d_pix : optional
        As in dd_fp_par_2d.
    norm : bool, optional
        Scale by pf.bp_norm (True, default) or return the bare adjoint.

    Returns
    -------
    img : (nx, ny) ndarray
        Back projection (float32).
    """
    return _bp_2d(sino, ang_arr, img_shape, 1.0, 1.0, du, su, d_pix, False,
                  norm)


def dd_fp_fan_2d(img, ang_arr, nu, DSO, DSD, du=1.0, su=0.0, d_pix=1.0):
    """
    Return the distance-driven flat-detector fan-beam projection.

    Parameters
    ----------
    img : (nx, ny) array_like
        Image, centred on the origin.
    ang_arr : (na,) array_like
        Gantry angles [rad].
    nu : int
        Number of detector bins.
    DSO, DSD : float
        Source-to-isocentre and source-to-detector distances [length].
    du, su, d_pix : optional
        As in dd_fp_par_2d.

    Returns
    -------
    sino : (na, nu) ndarray
        Bin-averaged line integrals (float32).
    """
    return _fp_2d(img, ang_arr, nu, DSO, DSD, du, su, d_pix, True)


def dd_bp_fan_2d(sino, ang_arr, img_shape, DSO, DSD, du=1.0, su=0.0,
                 d_pix=1.0, norm=True):
    """
    Return the distance-driven fan-beam back projection.

    Parameters
    ----------
    sino : (na, nu) array_like
        Sinogram.
    ang_arr : (na,) array_like
        Gantry angles [rad].
    img_shape : (nx, ny) tuple of int
        Image shape.
    DSO, DSD : float
        Source-to-isocentre and source-to-detector distances [length].
    du, su, d_pix, norm : optional
        As in dd_bp_par_2d.

    Returns
    -------
    img : (nx, ny) ndarray
        Back projection (float32).
    """
    return _bp_2d(sino, ang_arr, img_shape, DSO, DSD, du, su, d_pix, True,
                  norm)


# ----------------------------------------------------------------------------
# 3-D circular cone beam
# ----------------------------------------------------------------------------
@njit(fastmath=True, cache=True)
def _dd_p_cone_3d(img_xrow, img_yrow, sino, ang_arr, DSO, DSD, du, dv, su,
                  sv, d_pix, bp):
    """fp: sino += A img. bp: img_xrow, img_yrow += A^T sino (in place)."""
    ny, nz, nx = img_xrow.shape
    na, nv, nu = sino.shape

    x_bnd_arr = pf.boundspace(nx, d_pix)
    y_bnd_arr = pf.boundspace(ny, d_pix)
    z_bnd_arr = pf.boundspace(nz, d_pix)
    x_arr = pf.censpace(nx, d_pix)
    y_arr = pf.censpace(ny, d_pix)
    u_bnd_arr = pf.det_boundspace(nu, du, su)
    v_bnd_arr = pf.det_boundspace(nv, dv, sv)
    u_arr = pf.det_censpace(nu, du, su)
    v_arr = pf.det_censpace(nv, dv, sv)
    v_min = v_bnd_arr[0]
    v_max = v_bnd_arr[nv]
    scl = d_pix/(du*dv)

    n_max = max(nx, ny)
    u_row_buf = np.empty(n_max + 1, dtype=np.float32)
    mag_buf = np.empty(n_max, dtype=np.float32)
    det_vu = np.empty((nv, nu), dtype=np.float32)

    for ia in range(na):
        cos_ang = np.cos(ang_arr[ia])
        sin_ang = np.sin(ang_arr[ia])
        x_drv = abs(sin_ang) >= abs(cos_ang)
        img_rows = img_xrow if x_drv else img_yrow
        n_orth, _, n_drv = img_rows.shape

        p_drv_bnd_arr, p_orth_arr, o_drv_bnd_arr, o_orth_arr = _view_geom(
            cos_ang, sin_ang, x_bnd_arr, y_bnd_arr, x_arr, y_arr, x_drv)
        w_arr = pf.dd_weight_arr(cos_ang, sin_ang, u_arr, v_arr, DSD, True,
                                 x_drv)

        for iv in range(nv):
            for iu in range(nu):
                if bp:
                    det_vu[iv, iu] = sino[ia, iv, iu]*w_arr[iv, iu]*scl
                else:
                    det_vu[iv, iu] = 0.0

        for io in range(n_orth):
            u_row = u_row_buf[:n_drv + 1]
            mag_row = mag_buf[:n_drv]
            _project_row(u_row, p_drv_bnd_arr, p_orth_arr[io],
                         o_drv_bnd_arr, o_orth_arr[io], DSO, DSD, True)
            for k in range(n_drv):
                o_c = (0.5*(o_drv_bnd_arr[k] + o_drv_bnd_arr[k + 1])
                       + o_orth_arr[io])
                mag_row[k] = DSD/(DSO - o_c)
            mag_lo = mag_row.min()
            mag_hi = mag_row.max()
            flip = u_row[n_drv] < u_row[0]
            if flip:
                u_row = u_row[::-1]
                mag_row = mag_row[::-1]

            for iz in range(nz):
                z_l = z_bnd_arr[iz]
                z_r = z_bnd_arr[iz + 1]
                # Skip slabs whose whole row misses the detector in v
                if (max(z_r*mag_lo, z_r*mag_hi) <= v_min
                        or min(z_l*mag_lo, z_l*mag_hi) >= v_max):
                    continue
                row = img_rows[io, iz]
                if flip:
                    row = row[::-1]
                _sweep_cone(row, u_row, mag_row, z_l, z_r, u_bnd_arr,
                            v_bnd_arr, det_vu, bp)

        if not bp:
            for iv in range(nv):
                for iu in range(nu):
                    sino[ia, iv, iu] = det_vu[iv, iu]*w_arr[iv, iu]*scl


def _rows_3d(img):
    """Return img as (ny, nz, nx) and (nx, nz, ny), rows contiguous."""
    return (np.ascontiguousarray(img.transpose(1, 2, 0)),
            np.ascontiguousarray(img.transpose(0, 2, 1)))


def dd_fp_cone_3d(img, ang_arr, nu, nv, DSO, DSD, du=1.0, dv=1.0, su=0.0,
                  sv=0.0, d_pix=1.0, upsample=1):
    """
    Return the distance-driven flat-panel cone-beam projection.

    Parameters
    ----------
    img : (nx, ny, nz) array_like
        Volume, centred on the origin.
    ang_arr : (na,) array_like
        Gantry angles [rad].
    nu, nv : int
        Detector bins along u and v.
    DSO, DSD : float
        Source-to-isocentre and source-to-detector distances [length].
    du, dv : float, optional
        Bin sizes [length]. Default is 1.
    su, sv : float, optional
        Detector shifts [bins]. Default is 0.
    d_pix : float, optional
        Voxel size [length]. Default is 1.
    upsample : int, optional
        Split each voxel into upsample**3 voxels before projecting, which
        reduces the error of one magnification per voxel. Default is 1.

    Returns
    -------
    sino : (na, nv, nu) ndarray
        Bin-averaged line integrals (float32).
    """
    img, ang_arr, du, dv, su, sv, d_pix = pf.as_float32(
        img, ang_arr, du, dv, su, sv, d_pix)
    DSO, DSD = np.float64(DSO), np.float64(DSD)
    pf.check_fov(img.shape, d_pix, DSO)
    if upsample != 1:
        img = pf.upsample(img, upsample)
        d_pix = np.float32(d_pix/upsample)
    img_xrow, img_yrow = _rows_3d(img)
    sino = np.zeros((ang_arr.size, nv, nu), dtype=np.float32)
    _dd_p_cone_3d(img_xrow, img_yrow, sino, ang_arr, DSO, DSD, du, dv, su,
                  sv, d_pix, False)
    return sino


def dd_bp_cone_3d(sino, ang_arr, img_shape, DSO, DSD, du=1.0, dv=1.0,
                  su=0.0, sv=0.0, d_pix=1.0, norm=True, upsample=1):
    """
    Return the distance-driven cone-beam back projection.

    Parameters
    ----------
    sino : (na, nv, nu) array_like
        Sinogram.
    ang_arr : (na,) array_like
        Gantry angles [rad].
    img_shape : (nx, ny, nz) tuple of int
        Volume shape.
    DSO, DSD, du, dv, su, sv, d_pix : optional
        As in dd_fp_cone_3d.
    norm : bool, optional
        Scale by pf.bp_norm (True, default; computed with d_pix) or return
        the bare adjoint.
    upsample : int, optional
        As in dd_fp_cone_3d; with the same value the two are adjoint.
        Default is 1.

    Returns
    -------
    img : (nx, ny, nz) ndarray
        Back projection (float32).
    """
    sino, ang_arr, du, dv, su, sv, d_pix = pf.as_float32(
        sino, ang_arr, du, dv, su, sv, d_pix)
    DSO, DSD = np.float64(DSO), np.float64(DSD)
    pf.check_fov(img_shape, d_pix, DSO)
    nx, ny, nz = (n*upsample for n in img_shape)
    img_xrow = np.zeros((ny, nz, nx), dtype=np.float32)
    img_yrow = np.zeros((nx, nz, ny), dtype=np.float32)
    _dd_p_cone_3d(img_xrow, img_yrow, sino, ang_arr, DSO, DSD, du, dv, su,
                  sv, np.float32(d_pix/upsample), True)
    img = img_xrow.transpose(2, 0, 1) + img_yrow.transpose(0, 2, 1)
    if upsample != 1:
        img = pf.block_sum(img, upsample)
    if norm:
        img *= pf.bp_norm(ang_arr.size, d_pix, du, dv, 3)
    return np.ascontiguousarray(img)


# ----------------------------------------------------------------------------
# Translational line geometry, sinogram (nsrc_p, nsrc_z, nv, nu).
# ----------------------------------------------------------------------------
@njit(fastmath=True, inline='always', cache=True)
def _src_overlap(a_l, a_r, b_l, b_r, mag, runs, nrun, inv_len, point):
    """
    Return the overlap of bin [b_l, b_r] with the shadow [a_l - mag*t,
    a_r - mag*t] of one voxel, averaged over the valid source offsets t.

    The shadow averaged over a run [t0, t1] is a trapezoid of height
    min(W, S)/S (W = a_r - a_l, S = mag*(t1 - t0)) with corners
    sort4(a_l - mag*t1, a_l - mag*t0, a_r - mag*t1, a_r - mag*t0).
    """
    if point:
        return pf.overlap(a_l, a_r, b_l, b_r)
    width = a_r - a_l
    acc = 0.0
    for k in range(nrun):
        s0 = mag*runs[k, 0]
        s1 = mag*runs[k, 1]
        t0, t1, t2, t3 = pf.sort4(a_l - s1, a_l - s0, a_r - s1, a_r - s0)
        acc += min(width, s1 - s0)/mag*pf.trap_overlap(b_l, b_r, t0, t1, t2,
                                                       t3)
    return acc*inv_len


@njit(fastmath=True, parallel=True, cache=True)
def _dd_fp_line(sino, img_row, p_bnd_arr, o_arr, z_bnd_arr, u_bnd_arr,
                v_bnd_arr, src_p_arr, src_z_arr, runs_p, nrun_p, inv_len_p,
                runs_z, nrun_z, inv_len_z, hw_p, hw_z, point_p, point_z,
                du, dv, DSO, DSD):
    """sino += A img (unweighted, see dd_fp_line)."""
    n_orth, nz, n_drv = img_row.shape
    nsrc_p, nsrc_z, nv, nu = sino.shape
    inv_du = 1.0/du
    inv_dv = 1.0/dv
    u0 = u_bnd_arr[0]
    v0 = v_bnd_arr[0]

    for i_sp in prange(nsrc_p):            # each thread owns sino[i_sp]
        tmp_u = np.zeros(nu, dtype=np.float64)
        iu_lo = nu
        iu_hi = 0
        src_p = np.float64(src_p_arr[i_sp])
        for io in range(n_orth):
            mag = DSD/(DSO - o_arr[io])
            for iz in range(nz):
                for iu in range(iu_lo, iu_hi):
                    tmp_u[iu] = 0.0
                iu_lo = nu
                iu_hi = 0
                # Shadow of each voxel of the row on the u bins
                for ip in range(n_drv):
                    val = img_row[io, iz, ip]
                    if val == 0.0:
                        continue
                    a_l = mag*(p_bnd_arr[ip] - src_p)
                    a_r = mag*(p_bnd_arr[ip + 1] - src_p)
                    lo = (a_l - mag*hw_p - u0)*inv_du
                    hi = (a_r + mag*hw_p - u0)*inv_du
                    iu_min = max(0, int(np.floor(lo)))
                    iu_max = min(nu, int(np.floor(hi)) + 1)
                    for iu in range(iu_min, iu_max):
                        nr = nrun_p[i_sp, iu]
                        if nr == 0:
                            continue
                        w = _src_overlap(a_l, a_r, u_bnd_arr[iu],
                                         u_bnd_arr[iu + 1], mag,
                                         runs_p[i_sp, iu], nr,
                                         inv_len_p[i_sp, iu], point_p)
                        if w <= 0.0:
                            continue
                        tmp_u[iu] += val*w
                        iu_lo = min(iu_lo, iu)
                        iu_hi = max(iu_hi, iu + 1)
                if iu_lo >= iu_hi:
                    continue
                # Spread over the source heights and the v bins
                for i_sz in range(nsrc_z):
                    c_l = mag*(z_bnd_arr[iz] - src_z_arr[i_sz])
                    c_r = mag*(z_bnd_arr[iz + 1] - src_z_arr[i_sz])
                    lo = (c_l - mag*hw_z - v0)*inv_dv
                    hi = (c_r + mag*hw_z - v0)*inv_dv
                    iv_min = max(0, int(np.floor(lo)))
                    iv_max = min(nv, int(np.floor(hi)) + 1)
                    for iv in range(iv_min, iv_max):
                        nr = nrun_z[i_sz, iv]
                        if nr == 0:
                            continue
                        wv = _src_overlap(c_l, c_r, v_bnd_arr[iv],
                                          v_bnd_arr[iv + 1], mag,
                                          runs_z[i_sz, iv], nr,
                                          inv_len_z[i_sz, iv], point_z)
                        if wv <= 0.0:
                            continue
                        row = sino[i_sp, i_sz, iv]
                        for iu in range(iu_lo, iu_hi):
                            row[iu] += tmp_u[iu]*wv


@njit(fastmath=True, parallel=True, cache=True)
def _dd_bp_line(img_row, sino, p_bnd_arr, o_arr, z_bnd_arr, u_bnd_arr,
                v_bnd_arr, src_p_arr, src_z_arr, runs_p, nrun_p, inv_len_p,
                runs_z, nrun_z, inv_len_z, hw_p, hw_z, point_p, point_z,
                du, dv, DSO, DSD):
    """img += A^T sino (unweighted; exact adjoint of _dd_fp_line)."""
    n_orth, nz, n_drv = img_row.shape
    nsrc_p, nsrc_z, nv, nu = sino.shape
    inv_du = 1.0/du
    inv_dv = 1.0/dv
    u0 = u_bnd_arr[0]
    v0 = v_bnd_arr[0]

    for io in prange(n_orth):              # each thread owns img_row[io]
        mag = DSD/(DSO - o_arr[io])
        tmp_u = np.zeros(nu, dtype=np.float64)
        for i_sp in range(nsrc_p):
            src_p = np.float64(src_p_arr[i_sp])
            for iz in range(nz):
                tmp_u[:] = 0.0
                any_v = False
                for i_sz in range(nsrc_z):
                    c_l = mag*(z_bnd_arr[iz] - src_z_arr[i_sz])
                    c_r = mag*(z_bnd_arr[iz + 1] - src_z_arr[i_sz])
                    lo = (c_l - mag*hw_z - v0)*inv_dv
                    hi = (c_r + mag*hw_z - v0)*inv_dv
                    iv_min = max(0, int(np.floor(lo)))
                    iv_max = min(nv, int(np.floor(hi)) + 1)
                    for iv in range(iv_min, iv_max):
                        nr = nrun_z[i_sz, iv]
                        if nr == 0:
                            continue
                        wv = _src_overlap(c_l, c_r, v_bnd_arr[iv],
                                          v_bnd_arr[iv + 1], mag,
                                          runs_z[i_sz, iv], nr,
                                          inv_len_z[i_sz, iv], point_z)
                        if wv <= 0.0:
                            continue
                        any_v = True
                        row = sino[i_sp, i_sz, iv]
                        for iu in range(nu):
                            tmp_u[iu] += row[iu]*wv
                if not any_v:
                    continue
                for ip in range(n_drv):
                    a_l = mag*(p_bnd_arr[ip] - src_p)
                    a_r = mag*(p_bnd_arr[ip + 1] - src_p)
                    lo = (a_l - mag*hw_p - u0)*inv_du
                    hi = (a_r + mag*hw_p - u0)*inv_du
                    iu_min = max(0, int(np.floor(lo)))
                    iu_max = min(nu, int(np.floor(hi)) + 1)
                    acc = 0.0
                    for iu in range(iu_min, iu_max):
                        nr = nrun_p[i_sp, iu]
                        if nr == 0:
                            continue
                        w = _src_overlap(a_l, a_r, u_bnd_arr[iu],
                                         u_bnd_arr[iu + 1], mag,
                                         runs_p[i_sp, iu], nr,
                                         inv_len_p[i_sp, iu], point_p)
                        acc += tmp_u[iu]*w
                    img_row[io, iz, ip] += acc


def src_lets_runs(n_det, wsrc, nsrc_lets=1, src_lets_mask=None, n_src=1,
                  kmax=None):
    """
    Return the valid parts of each source as runs, for dd_fp_line.

    Parameters
    ----------
    n_det : int
        Detector bins along this axis (nu or nv).
    wsrc : float
        Source width [length]; 0 means point sources.
    nsrc_lets : int, optional
        Sourcelets across each source. Default is 1.
    src_lets_mask : (n_src, n_det, nsrc_lets) array_like of bool, optional
        True where the ray from a sourcelet to a detector bin counts.
        Default is every sourcelet.
    n_src : int, optional
        Number of sources when src_lets_mask is not given. Default is 1.
    kmax : int, optional
        Maximum runs per (source, bin). Default is the most needed.

    Returns
    -------
    runs : (n_src, n_det, kmax, 2) ndarray
        Run limits [t0, t1] relative to the source centre [length].
    nrun : (n_src, n_det) ndarray of int
        Runs per (source, bin).
    inv_len : (n_src, n_det) ndarray
        1/(total valid length), 0 where nothing is valid (1 for point
        sources).
    """
    if src_lets_mask is None:
        mask = np.ones((n_src, n_det, nsrc_lets), dtype=bool)
    else:
        mask = np.asarray(src_lets_mask, dtype=bool)
        if mask.ndim != 3 or mask.shape[1:] != (n_det, nsrc_lets):
            raise ValueError(f"src_lets_mask shape {mask.shape}: expected "
                             f"(n_src, {n_det}, {nsrc_lets})")
    n_src = mask.shape[0]
    if wsrc <= 0.0:
        nrun = mask.any(axis=-1).astype(np.int64)
        runs = np.zeros((n_src, n_det, 1, 2))
        return runs, nrun, nrun.astype(np.float64)
    d_let = wsrc/nsrc_lets
    lets = (np.arange(nsrc_lets) - (nsrc_lets - 1)/2.0)*d_let
    pad = np.zeros((n_src, n_det, 1), dtype=np.int8)
    step = np.diff(np.concatenate([pad, mask.astype(np.int8), pad], axis=-1),
                   axis=-1)
    sb, sd, se = np.nonzero(step == 1)          # run starts
    _, _, ee = np.nonzero(step == -1)           # run ends (exclusive)
    key = sb*n_det + sd
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    rank = np.arange(key.size) - first[inv]
    need = int(rank.max()) + 1 if rank.size else 1
    kmax = need if kmax is None else kmax
    if need > kmax:
        raise ValueError(f"{need} runs per bin needed, kmax = {kmax}")
    runs = np.zeros((n_src, n_det, kmax, 2))
    runs[sb, sd, rank, 0] = lets[se] - 0.5*d_let
    runs[sb, sd, rank, 1] = lets[ee - 1] + 0.5*d_let
    nrun = np.zeros((n_src, n_det), dtype=np.int64)
    np.add.at(nrun, (sb, sd), 1)
    n_valid = mask.sum(axis=-1)
    inv_len = np.where(n_valid > 0, 1.0/(np.maximum(n_valid, 1)*d_let), 0.0)
    return runs, nrun, inv_len


def _line_grids(img_shape, nu, nv, src_p_arr, src_z_arr, DSO, DSD, du, dv,
                su, sv, d_pix, wsrc_p, wsrc_z, nsrc_lets, src_lets_mask_p,
                src_lets_mask_z):
    """Return the kernel arguments and the per-bin weight, (nv, nu)."""
    nx, ny, nz = img_shape
    if 0.5*nx*d_pix >= DSO:
        raise ValueError(f"volume reaches x = {0.5*nx*d_pix}: it must lie "
                         f"in front of the sources (x < DSO = {DSO})")
    src_p_arr = np.atleast_1d(np.asarray(src_p_arr, dtype=np.float64))
    src_z_arr = np.atleast_1d(np.asarray(src_z_arr, dtype=np.float64))
    runs_p = src_lets_runs(nu, wsrc_p, nsrc_lets, src_lets_mask_p,
                           src_p_arr.size)
    runs_z = src_lets_runs(nv, wsrc_z, nsrc_lets, src_lets_mask_z,
                           src_z_arr.size)
    if runs_p[0].shape[0] != src_p_arr.size or \
            runs_z[0].shape[0] != src_z_arr.size:
        raise ValueError("src_lets_mask_p/z must have one row per source")
    u_arr = pf.det_censpace(nu, du, su).astype(np.float64)
    v_arr = pf.det_censpace(nv, dv, sv).astype(np.float64)
    # Path length per slab d_pix/cos(psi); 1/(du*dv) averages over a bin
    w_vu = np.sqrt(DSD**2 + u_arr[None, :]**2 + v_arr[:, None]**2)/DSD
    w_vu = (w_vu*d_pix/(du*dv)).astype(np.float32)
    grids = (pf.boundspace(ny, d_pix).astype(np.float64),
             pf.censpace(nx, d_pix).astype(np.float64),
             pf.boundspace(nz, d_pix).astype(np.float64),
             pf.det_boundspace(nu, du, su).astype(np.float64),
             pf.det_boundspace(nv, dv, sv).astype(np.float64),
             src_p_arr, src_z_arr, *runs_p, *runs_z,
             np.float64(0.5*wsrc_p), np.float64(0.5*wsrc_z),
             wsrc_p <= 0.0, wsrc_z <= 0.0, np.float64(du), np.float64(dv),
             np.float64(DSO), np.float64(DSD))
    return grids, w_vu


def dd_fp_line(img, nu, nv, src_p_arr, src_z_arr, DSO, DSD, du=1.0, dv=1.0,
               su=0.0, sv=0.0, d_pix=1.0, wsrc_p=0.0, wsrc_z=0.0,
               nsrc_lets=1, src_lets_mask_p=None, src_lets_mask_z=None):
    """
    Return the distance-driven projection in the line geometry.

    Parameters
    ----------
    img : (nx, ny, nz) array_like
        Volume, centred on the origin.
    nu, nv : int
        Detector bins along y (u) and z (v).
    src_p_arr, src_z_arr : (nsrc_p,), (nsrc_z,) array_like
        Source centres along y and z [length].
    DSO : float
        Distance from the centre to the source plane x = DSO [length].
    DSD : float
        Distance from each source to its detector plane [length].
    du, dv : float, optional
        Bin sizes [length]. Default is 1.
    su, sv : float, optional
        Detector shifts relative to the source [bins]. Default is 0.
    d_pix : float, optional
        Voxel size [length]. Default is 1.
    wsrc_p, wsrc_z : float, optional
        Source widths along y and z [length]. Default 0: point sources.
    nsrc_lets : int, optional
        Sourcelets across each source, the resolution of the masks.
        Default is 1.
    src_lets_mask_p : (nsrc_p, nu, nsrc_lets) array_like of bool, optional
        Sourcelets whose ray to each u bin counts (gaps, dead elements).
        Default is all.
    src_lets_mask_z : (nsrc_z, nv, nsrc_lets) array_like of bool, optional
        The same in z.

    Returns
    -------
    sino : (nsrc_p, nsrc_z, nv, nu) ndarray
        Line integrals averaged over each bin and over the valid part of
        its source (float32); 0 where a bin has no valid sourcelet.

    Raises
    ------
    ValueError
        If the volume reaches the source plane or a mask has the wrong
        shape.

    Notes
    -----
    Sources sit at (DSO, p, z), the gantry source at angle 0; detector
    point (u, v) at (DSO - DSD, p + u, z + v). The valid part of a wide
    source is exact: the shadow of a voxel averaged over it is a
    trapezoid (pf.trap_overlap). Other directions of view follow by
    rotating the volume, e.g. np.rot90(img, -k, axes=(0, 1)) for the
    source at angle k*pi/2.
    """
    img, d_pix = pf.as_float32(img, d_pix)
    grids, w_vu = _line_grids(img.shape, nu, nv, src_p_arr, src_z_arr, DSO,
                              DSD, du, dv, su, sv, d_pix, wsrc_p, wsrc_z,
                              nsrc_lets, src_lets_mask_p, src_lets_mask_z)
    sino = np.zeros((grids[5].size, grids[6].size, nv, nu), dtype=np.float32)
    _dd_fp_line(sino, np.ascontiguousarray(img.transpose(0, 2, 1)), *grids)
    sino *= w_vu
    return sino


def dd_bp_line(sino, img_shape, src_p_arr, src_z_arr, DSO, DSD, du=1.0,
               dv=1.0, su=0.0, sv=0.0, d_pix=1.0, wsrc_p=0.0, wsrc_z=0.0,
               nsrc_lets=1, src_lets_mask_p=None, src_lets_mask_z=None,
               norm=True):
    """
    Return the distance-driven back projection in the line geometry.

    Parameters
    ----------
    sino : (nsrc_p, nsrc_z, nv, nu) array_like
        Sinogram.
    img_shape : (nx, ny, nz) tuple of int
        Volume shape.
    src_p_arr, src_z_arr, DSO, DSD, du, dv, su, sv, d_pix, wsrc_p, \
wsrc_z, nsrc_lets, src_lets_mask_p, src_lets_mask_z :
        As in dd_fp_line.
    norm : bool, optional
        Scale by pf.bp_norm with nsrc_p*nsrc_z views (True, default) or
        return the bare adjoint.

    Returns
    -------
    img : (nx, ny, nz) ndarray
        Back projection (float32).
    """
    sino, d_pix = pf.as_float32(sino, d_pix)
    nx, ny, nz = img_shape
    grids, w_vu = _line_grids(img_shape, sino.shape[-1], sino.shape[-2],
                              src_p_arr, src_z_arr, DSO, DSD, du, dv, su, sv,
                              d_pix, wsrc_p, wsrc_z, nsrc_lets,
                              src_lets_mask_p, src_lets_mask_z)
    if sino.shape[:2] != (grids[5].size, grids[6].size):
        raise ValueError(f"sino shape {sino.shape}: expected (nsrc_p, "
                         "nsrc_z, nv, nu) with one row per source")
    img_row = np.zeros((nx, nz, ny), dtype=np.float32)
    _dd_bp_line(img_row, np.ascontiguousarray(sino*w_vu), *grids)
    img = img_row.transpose(0, 2, 1)
    if norm:
        img = img*pf.bp_norm(sino.shape[0]*sino.shape[1], d_pix, du, dv, 3)
    return np.ascontiguousarray(img)
