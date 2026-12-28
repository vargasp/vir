"""
Distance-driven projectors.

For each view the image is swept along its driving axis (x if
|sin| >= |cos|, else y), one row of the orthogonal axis at a time. The
row's pixel boundaries are projected onto the detector and merged with the
bin boundaries, O(n_drv + nu) per row. The path-length weight
|r|/|r_orth| is computed per bin from the actual ray direction and
applied outside the sweep, so the sweep itself is pure geometry.

Geometries: 2-D parallel and fan beam, 3-D circular cone beam, and the
translational square geometry of vir.proj.rd.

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
    nsrc_p, nsrc_z, dsrc_p, dsrc_z, ssrc_p, ssrc_z
                                source grid of the square geometry, as in
                                vir.proj.rd

Conventions
-----------
As in vir.proj.pf. dd returns bin-averaged line integrals; its back
projection is the exact adjoint of its forward projection.

Square geometry: as in vir.proj.rd, sinograms (4, nsrc_p, nsrc_z, nv,
nu). Internally the kernels use (nsrc_p, nsrc_z, nv, nu, 4), which lets
one sweep fill all four sides; the public functions move the side axis
to the front. In each
side's frame the orthogonal slabs are parallel to the detector, so one
magnification per slab is exact. Side k reads (n_o = n_orth,
n_d = n_drv, with nx = ny):

    0: img_yrow[io, iz, ip]               1: img_xrow[io, iz, n_d-1-ip]
    2: img_yrow[n_o-1-io, iz, n_d-1-ip]   3: img_xrow[n_o-1-io, iz, ip]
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
# Translational square geometry. Kernels use (nsrc_p, nsrc_z, nv, nu, 4).
# ----------------------------------------------------------------------------
@njit(fastmath=True, parallel=True, cache=True)
def _dd_fp_square(sino, img_yrow, img_xrow, p_bnd_arr, o_arr, z_bnd_arr,
                  u_bnd_arr, v_bnd_arr, src_p_arr, src_z_arr, du, dv, DSO,
                  DSD):
    """sino += A img for all four sides (unweighted, kernel layout)."""
    n_orth, nz, n_drv = img_yrow.shape
    nsrc_p, nsrc_z, nv, nu, _ = sino.shape
    inv_du = np.float32(1.0)/du
    inv_dv = np.float32(1.0)/dv
    u0 = u_bnd_arr[0]
    v0 = v_bnd_arr[0]
    mag_arr = DSD/(DSO - o_arr)

    for i_sp in prange(nsrc_p):            # each thread owns sino[i_sp]
        tmp_u = np.zeros((nu, 4), dtype=np.float32)
        iu_lo = nu
        iu_hi = 0

        for io in range(n_orth):
            mag = mag_arr[io]
            if mag <= 0.0:
                continue
            prj_p_bnd_arr = mag*p_bnd_arr
            prj_z_bnd_arr = mag*z_bnd_arr
            prj_src_p = mag*src_p_arr[i_sp]
            prj_src_z_arr = mag*src_z_arr
            io_f = n_orth - 1 - io

            for iz in range(nz):
                vz_l_arr = prj_z_bnd_arr[iz] - prj_src_z_arr
                vz_r_arr = prj_z_bnd_arr[iz + 1] - prj_src_z_arr

                for iu in range(iu_lo, iu_hi):
                    for k in range(4):
                        tmp_u[iu, k] = np.float32(0.0)
                iu_lo = nu
                iu_hi = 0

                for ip in range(n_drv):
                    p_l = prj_p_bnd_arr[ip] - prj_src_p
                    p_r = prj_p_bnd_arr[ip + 1] - prj_src_p
                    iu_min = max(0, int(np.floor((p_l - u0)*inv_du)))
                    iu_max = min(nu, int(np.floor((p_r - u0)*inv_du)) + 1)
                    if iu_min >= iu_max:
                        continue
                    val0 = img_yrow[io, iz, ip]
                    val1 = img_xrow[io, iz, n_drv - 1 - ip]
                    val2 = img_yrow[io_f, iz, n_drv - 1 - ip]
                    val3 = img_xrow[io_f, iz, ip]
                    iu_lo = min(iu_lo, iu_min)
                    iu_hi = max(iu_hi, iu_max)
                    for iu in range(iu_min, iu_max):
                        ov_u = pf.overlap(p_l, p_r, u_bnd_arr[iu],
                                          u_bnd_arr[iu + 1])
                        tmp_u[iu, 0] += val0*ov_u
                        tmp_u[iu, 1] += val1*ov_u
                        tmp_u[iu, 2] += val2*ov_u
                        tmp_u[iu, 3] += val3*ov_u

                for i_sz in range(nsrc_z):
                    vz_l = vz_l_arr[i_sz]
                    vz_r = vz_r_arr[i_sz]
                    iv_min = max(0, int(np.floor((vz_l - v0)*inv_dv)))
                    iv_max = min(nv, int(np.floor((vz_r - v0)*inv_dv)) + 1)
                    if iv_min >= iv_max:
                        continue
                    sino_blk = sino[i_sp, i_sz]
                    for iv in range(iv_min, iv_max):
                        ov_v = pf.overlap(vz_l, vz_r, v_bnd_arr[iv],
                                          v_bnd_arr[iv + 1])
                        if ov_v <= 0.0:
                            continue
                        for iu in range(iu_lo, iu_hi):
                            for k in range(4):
                                sino_blk[iv, iu, k] += tmp_u[iu, k]*ov_v


@njit(fastmath=True, parallel=True, cache=True)
def _dd_bp_square(img_yrow, img_xrow, sino, p_bnd_arr, o_arr, z_bnd_arr,
                  u_bnd_arr, v_bnd_arr, src_p_arr, src_z_arr, du, dv, DSO,
                  DSD):
    """img += A^T sino for all four sides (exact adjoint of _dd_fp_square)."""
    n_orth, nz, n_drv = img_yrow.shape
    nsrc_p, nsrc_z, nv, nu, _ = sino.shape
    inv_du = np.float32(1.0)/du
    inv_dv = np.float32(1.0)/dv
    u0 = u_bnd_arr[0]
    v0 = v_bnd_arr[0]
    mag_arr = DSD/(DSO - o_arr)

    # Slab io writes rows io and n_orth-1-io. Give each thread a mirrored
    # pair of slabs so no two threads write the same row.
    for i_pair in prange((n_orth + 1)//2):
        tmp_v = np.zeros((nu, 4), dtype=np.float32)
        for k_pair in range(2):
            i_lo = np.int64(i_pair)
            io = i_lo if k_pair == 0 else n_orth - 1 - i_lo
            if k_pair == 1 and io == i_lo:
                break
            mag = mag_arr[io]
            if mag <= 0.0:
                continue
            io_f = n_orth - 1 - io
            prj_p_bnd_arr = mag*p_bnd_arr
            prj_z_bnd_arr = mag*z_bnd_arr
            prj_src_p_arr = mag*src_p_arr
            prj_src_z_arr = mag*src_z_arr

            for i_sp in range(nsrc_p):
                prj_src_p = prj_src_p_arr[i_sp]
                for iz in range(nz):
                    vz_l_arr = prj_z_bnd_arr[iz] - prj_src_z_arr
                    vz_r_arr = prj_z_bnd_arr[iz + 1] - prj_src_z_arr
                    tmp_v[:, :] = 0.0
                    for i_sz in range(nsrc_z):
                        vz_l = vz_l_arr[i_sz]
                        vz_r = vz_r_arr[i_sz]
                        iv_min = max(0, int(np.floor((vz_l - v0)*inv_dv)))
                        iv_max = min(nv,
                                     int(np.floor((vz_r - v0)*inv_dv)) + 1)
                        for iv in range(iv_min, iv_max):
                            ov_v = pf.overlap(vz_l, vz_r, v_bnd_arr[iv],
                                              v_bnd_arr[iv + 1])
                            if ov_v <= 0.0:
                                continue
                            sino_blk = sino[i_sp, i_sz, iv]
                            for iu in range(nu):
                                for k in range(4):
                                    tmp_v[iu, k] += sino_blk[iu, k]*ov_v

                    for ip in range(n_drv):
                        p_l = prj_p_bnd_arr[ip] - prj_src_p
                        p_r = prj_p_bnd_arr[ip + 1] - prj_src_p
                        iu_min = max(0, int(np.floor((p_l - u0)*inv_du)))
                        iu_max = min(nu,
                                     int(np.floor((p_r - u0)*inv_du)) + 1)
                        if iu_min >= iu_max:
                            continue
                        acc0 = np.float32(0.0)
                        acc1 = np.float32(0.0)
                        acc2 = np.float32(0.0)
                        acc3 = np.float32(0.0)
                        for iu in range(iu_min, iu_max):
                            ov_u = pf.overlap(p_l, p_r, u_bnd_arr[iu],
                                              u_bnd_arr[iu + 1])
                            acc0 += tmp_v[iu, 0]*ov_u
                            acc1 += tmp_v[iu, 1]*ov_u
                            acc2 += tmp_v[iu, 2]*ov_u
                            acc3 += tmp_v[iu, 3]*ov_u
                        img_yrow[io, iz, ip] += acc0
                        img_xrow[io, iz, n_drv - 1 - ip] += acc1
                        img_yrow[io_f, iz, n_drv - 1 - ip] += acc2
                        img_xrow[io_f, iz, ip] += acc3


def _square_grids(n, nz, nu, nv, nsrc_p, nsrc_z, du, dv, dsrc_p, dsrc_z,
                  su, sv, ssrc_p, ssrc_z, DSD, d_pix):
    """Return the kernel grids and the per-bin weight, (nv, nu, 1)."""
    p_bnd_arr = pf.boundspace(n, d_pix)
    o_arr = pf.censpace(n, d_pix)               # slab centres
    z_bnd_arr = pf.boundspace(nz, d_pix)
    u_bnd_arr = pf.det_boundspace(nu, du, su)   # relative to the source
    v_bnd_arr = pf.det_boundspace(nv, dv, sv)
    src_p_arr = pf.censpace(nsrc_p, dsrc_p, ssrc_p)
    src_z_arr = pf.censpace(nsrc_z, dsrc_z, ssrc_z)
    # Path length per slab is d_pix/cos(psi); 1/(du*dv) averages over a bin
    u_arr = pf.det_censpace(nu, du, su)
    v_arr = pf.det_censpace(nv, dv, sv)
    w_vu = np.sqrt(DSD**2 + u_arr[None, :]**2 + v_arr[:, None]**2)/DSD
    w_vu = (w_vu*d_pix/(du*dv)).astype(np.float32)[:, :, None]
    grids = (p_bnd_arr, o_arr, z_bnd_arr, u_bnd_arr, v_bnd_arr, src_p_arr,
             src_z_arr)
    return grids, w_vu


def _check_square_img(img_shape):
    """Raise ValueError unless the volume is square in x and y."""
    if img_shape[0] != img_shape[1]:
        raise ValueError(f"img_shape {tuple(img_shape)}: the square "
                         "geometry needs nx == ny")


def dd_fp_square(img, nu, nv, nsrc_p, nsrc_z, DSO, DSD, du=1.0, dv=1.0,
                 dsrc_p=1.0, dsrc_z=1.0, su=0.0, sv=0.0, ssrc_p=0.0,
                 ssrc_z=0.0, d_pix=1.0):
    """
    Return the distance-driven projection in the square geometry.

    Parameters
    ----------
    img : (n, n, nz) array_like
        Volume, centred on the origin; nx must equal ny.
    nu, nv : int
        Detector bins along the side (u) and in z (v).
    nsrc_p, nsrc_z : int
        Source positions along each side and in z.
    DSO : float
        Distance from the centre to each source plane [length].
    DSD : float
        Distance from each source to its detector plane [length].
    du, dv : float, optional
        Bin sizes [length]. Default is 1.
    dsrc_p, dsrc_z : float, optional
        Source spacing [length]. Default is 1.
    su, sv : float, optional
        Detector shifts relative to the source [bins]. Default is 0.
    ssrc_p, ssrc_z : float, optional
        Shift of the source grid [length]. Default is 0.
    d_pix : float, optional
        Voxel size [length]. Default is 1.

    Returns
    -------
    sino : (4, nsrc_p, nsrc_z, nv, nu) ndarray
        Bin-averaged line integrals (float32).

    Raises
    ------
    ValueError
        If nx != ny or the volume does not fit inside DSO.
    """
    _check_square_img(np.shape(img))
    img, du, dv, dsrc_p, dsrc_z, su, sv, ssrc_p, ssrc_z, d_pix = \
        pf.as_float32(img, du, dv, dsrc_p, dsrc_z, su, sv, ssrc_p, ssrc_z,
                      d_pix)
    DSO, DSD = np.float64(DSO), np.float64(DSD)
    pf.check_fov(img.shape, d_pix, DSO)
    nx, _, nz = img.shape
    img_xrow, img_yrow = _rows_3d(img)
    grids, w_vu = _square_grids(nx, nz, nu, nv, nsrc_p, nsrc_z, du, dv,
                                dsrc_p, dsrc_z, su, sv, ssrc_p, ssrc_z, DSD,
                                d_pix)
    sino = np.zeros((nsrc_p, nsrc_z, nv, nu, 4), dtype=np.float32)
    _dd_fp_square(sino, img_yrow, img_xrow, *grids, du, dv, DSO, DSD)
    sino *= w_vu
    return np.ascontiguousarray(np.moveaxis(sino, 4, 0))


def dd_bp_square(sino, img_shape, DSO, DSD, du=1.0, dv=1.0, dsrc_p=1.0,
                 dsrc_z=1.0, su=0.0, sv=0.0, ssrc_p=0.0, ssrc_z=0.0,
                 d_pix=1.0, norm=True):
    """
    Return the distance-driven back projection in the square geometry.

    Parameters
    ----------
    sino : (4, nsrc_p, nsrc_z, nv, nu) array_like
        Sinogram.
    img_shape : (n, n, nz) tuple of int
        Volume shape; nx must equal ny.
    DSO, DSD, du, dv, dsrc_p, dsrc_z, su, sv, ssrc_p, ssrc_z, d_pix : \
optional
        As in dd_fp_square.
    norm : bool, optional
        Scale by pf.bp_norm with 4*nsrc_p*nsrc_z views (True, default) or
        return the bare adjoint.

    Returns
    -------
    img : (n, n, nz) ndarray
        Back projection (float32).
    """
    _check_square_img(img_shape)
    sino, du, dv, dsrc_p, dsrc_z, su, sv, ssrc_p, ssrc_z, d_pix = \
        pf.as_float32(sino, du, dv, dsrc_p, dsrc_z, su, sv, ssrc_p, ssrc_z,
                      d_pix)
    if sino.ndim != 5 or sino.shape[0] != 4:
        raise ValueError(f"sino shape {sino.shape}: expected "
                         "(4, nsrc_p, nsrc_z, nv, nu)")
    DSO, DSD = np.float64(DSO), np.float64(DSD)
    pf.check_fov(img_shape, d_pix, DSO)
    nx, ny, nz = img_shape
    _, nsrc_p, nsrc_z, nv, nu = sino.shape
    grids, w_vu = _square_grids(nx, nz, nu, nv, nsrc_p, nsrc_z, du, dv,
                                dsrc_p, dsrc_z, su, sv, ssrc_p, ssrc_z, DSD,
                                d_pix)
    sino_w = np.ascontiguousarray(np.moveaxis(sino, 0, 4)*w_vu)
    img_xrow = np.zeros((ny, nz, nx), dtype=np.float32)
    img_yrow = np.zeros((nx, nz, ny), dtype=np.float32)
    _dd_bp_square(img_yrow, img_xrow, sino_w, *grids, du, dv, DSO, DSD)
    img = img_xrow.transpose(2, 0, 1) + img_yrow.transpose(0, 2, 1)
    if norm:
        img *= pf.bp_norm(4*nsrc_p*nsrc_z, d_pix, du, dv, 3)
    return np.ascontiguousarray(img)
