"""
Pixel-driven separable-footprint projectors (SF-TR): each voxel projects
to a trapezoid in u, whose corners are the four projected pixel corners,
times a rectangle in v.

The footprint height makes its area equal the voxel's integrated line
integral: amp = d_pix*mag/(cos(psi)*w_eff), with w_eff the trapezoid area
at unit height, mag = DSD/(DSO - o) (1 for parallel beams) and psi the
angle of the ray through the voxel centre. In 2-D parallel beam the
projected square is exactly a trapezoid, so the model is exact there.

Variables
---------
Stems and affixes follow the package variable library and vir.proj.pf.
Symbols used only here:

    u_crn             (nx + 1, ny + 1)  u of every pixel corner
    w_eff             float             trapezoid area at unit height
    amp               float             footprint height
    scl               float             d_pix/du (2-D) or d_pix/(du*dv)

Conventions
-----------
As in vir.proj.pf. pd returns bin-averaged line integrals; its back
projection is the exact adjoint of its forward projection.
"""

import numpy as np

from vir.proj import pf
from vir.proj.pf import njit


@njit(fastmath=True, inline='always', cache=True)
def _proj_u(x, y, cos_ang, sin_ang, DSO, DSD, fan):
    """Return the detector u of the point (x, y)."""
    p = pf.rot_p(x, y, cos_ang, sin_ang)
    if fan:
        return pf.proj_fan(p, pf.rot_o(x, y, cos_ang, sin_ang), DSO, DSD)
    return p


@njit(fastmath=True, cache=True)
def _corner_u_grid(u_crn, x_bnd_arr, y_bnd_arr, cos_ang, sin_ang, DSO, DSD,
                   fan):
    """Fill u_crn (nx + 1, ny + 1) with the u of every pixel corner."""
    for ix in range(x_bnd_arr.size):
        for iy in range(y_bnd_arr.size):
            u_crn[ix, iy] = _proj_u(x_bnd_arr[ix], y_bnd_arr[iy],
                                    cos_ang, sin_ang, DSO, DSD, fan)


@njit(fastmath=True, inline='always', cache=True)
def _footprint_u(u_crn, ix, iy):
    """Return the sorted trapezoid corners of pixel (ix, iy) and w_eff."""
    t0, t1, t2, t3 = pf.sort4(u_crn[ix, iy], u_crn[ix + 1, iy],
                              u_crn[ix, iy + 1], u_crn[ix + 1, iy + 1])
    return t0, t1, t2, t3, 0.5*(t3 + t2 - t1 - t0)


# ----------------------------------------------------------------------------
# 2-D parallel and fan beam
# ----------------------------------------------------------------------------
@njit(fastmath=True, cache=True)
def _pd_p_2d(img, sino, ang_arr, DSO, DSD, du, su, d_pix, fan, bp):
    """fp: sino += A img. bp: img += A^T sino (in place)."""
    nx, ny = img.shape
    na, nu = sino.shape

    x_bnd_arr = pf.boundspace(nx, d_pix)
    y_bnd_arr = pf.boundspace(ny, d_pix)
    x_arr = pf.censpace(nx, d_pix)
    y_arr = pf.censpace(ny, d_pix)
    u_bnd_arr = pf.det_boundspace(nu, du, su)
    scl = d_pix/du

    u_crn = np.empty((nx + 1, ny + 1), dtype=np.float32)

    for ia in range(na):
        cos_ang = np.cos(ang_arr[ia])
        sin_ang = np.sin(ang_arr[ia])
        _corner_u_grid(u_crn, x_bnd_arr, y_bnd_arr, cos_ang, sin_ang, DSO,
                       DSD, fan)

        for ix in range(nx):
            for iy in range(ny):
                if not bp and img[ix, iy] == 0:
                    continue

                t0, t1, t2, t3, w_eff = _footprint_u(u_crn, ix, iy)
                iu0, iu1 = pf.bin_range(u_bnd_arr, t0, t3)
                if iu0 >= iu1 or w_eff <= 0:
                    continue

                if fan:
                    p_c = pf.rot_p(x_arr[ix], y_arr[iy], cos_ang, sin_ang)
                    o_c = pf.rot_o(x_arr[ix], y_arr[iy], cos_ang, sin_ang)
                    mag = DSD/(DSO - o_c)
                    amp = d_pix*mag/(pf.cos_psi(mag*p_c, 0.0, DSD)*w_eff)
                else:
                    amp = d_pix/w_eff

                if bp:
                    acc = 0.0
                    for iu in range(iu0, iu1):
                        acc += sino[ia, iu]*pf.trap_overlap(
                            u_bnd_arr[iu], u_bnd_arr[iu + 1],
                            t0, t1, t2, t3)
                    img[ix, iy] += acc*amp*scl
                else:
                    val = img[ix, iy]*amp*scl
                    for iu in range(iu0, iu1):
                        sino[ia, iu] += val*pf.trap_overlap(
                            u_bnd_arr[iu], u_bnd_arr[iu + 1],
                            t0, t1, t2, t3)


def _fp_2d(img, ang_arr, nu, DSO, DSD, du, su, d_pix, fan):
    """Convert inputs and run the 2-D forward kernel."""
    img, ang_arr, du, su, d_pix = pf.as_float32(img, ang_arr, du, su,
                                                d_pix)
    DSO, DSD = np.float64(DSO), np.float64(DSD)
    if fan:
        pf.check_fov(img.shape, d_pix, DSO)
    sino = np.zeros((ang_arr.size, nu), dtype=np.float32)
    _pd_p_2d(img, sino, ang_arr, DSO, DSD, du, su, d_pix, fan, False)
    return sino


def _bp_2d(sino, ang_arr, img_shape, DSO, DSD, du, su, d_pix, fan, norm):
    """Convert inputs and run the 2-D back-projection kernel."""
    sino, ang_arr, du, su, d_pix = pf.as_float32(sino, ang_arr, du, su,
                                                 d_pix)
    DSO, DSD = np.float64(DSO), np.float64(DSD)
    if fan:
        pf.check_fov(img_shape, d_pix, DSO)
    img = np.zeros(img_shape, dtype=np.float32)
    _pd_p_2d(img, sino, ang_arr, DSO, DSD, du, su, d_pix, fan, True)
    if norm:
        img *= pf.bp_norm(ang_arr.size, d_pix, du)
    return img


def pd_fp_par_2d(img, ang_arr, nu, du=1.0, su=0.0, d_pix=1.0):
    """
    Return the separable-footprint parallel-beam projection of an image.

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


def pd_bp_par_2d(sino, ang_arr, img_shape, du=1.0, su=0.0, d_pix=1.0,
                 norm=True):
    """
    Return the separable-footprint parallel-beam back projection.

    Parameters
    ----------
    sino : (na, nu) array_like
        Sinogram.
    ang_arr : (na,) array_like
        Gantry angles [rad].
    img_shape : (nx, ny) tuple of int
        Image shape.
    du, su, d_pix : optional
        As in pd_fp_par_2d.
    norm : bool, optional
        Scale by pf.bp_norm (True, default) or return the bare adjoint.

    Returns
    -------
    img : (nx, ny) ndarray
        Back projection (float32).
    """
    return _bp_2d(sino, ang_arr, img_shape, 1.0, 1.0, du, su, d_pix, False,
                  norm)


def pd_fp_fan_2d(img, ang_arr, nu, DSO, DSD, du=1.0, su=0.0, d_pix=1.0):
    """
    Return the separable-footprint flat-detector fan-beam projection.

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
        As in pd_fp_par_2d.

    Returns
    -------
    sino : (na, nu) ndarray
        Bin-averaged line integrals (float32).
    """
    return _fp_2d(img, ang_arr, nu, DSO, DSD, du, su, d_pix, True)


def pd_bp_fan_2d(sino, ang_arr, img_shape, DSO, DSD, du=1.0, su=0.0,
                 d_pix=1.0, norm=True):
    """
    Return the separable-footprint fan-beam back projection.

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
        As in pd_bp_par_2d.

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
def _pd_p_cone_3d(img, sino, ang_arr, DSO, DSD, du, dv, su, sv, d_pix, bp):
    """fp: sino += A img. bp: img += A^T sino (in place)."""
    nx, ny, nz = img.shape
    na, nu, nv = sino.shape

    x_bnd_arr = pf.boundspace(nx, d_pix)
    y_bnd_arr = pf.boundspace(ny, d_pix)
    z_bnd_arr = pf.boundspace(nz, d_pix)
    x_arr = pf.censpace(nx, d_pix)
    y_arr = pf.censpace(ny, d_pix)
    z_arr = pf.censpace(nz, d_pix)
    u_bnd_arr = pf.det_boundspace(nu, du, su)
    v_bnd_arr = pf.det_boundspace(nv, dv, sv)
    scl = d_pix/(du*dv)

    u_crn = np.empty((nx + 1, ny + 1), dtype=np.float32)

    for ia in range(na):
        cos_ang = np.cos(ang_arr[ia])
        sin_ang = np.sin(ang_arr[ia])
        _corner_u_grid(u_crn, x_bnd_arr, y_bnd_arr, cos_ang, sin_ang, DSO,
                       DSD, True)

        for ix in range(nx):
            for iy in range(ny):
                t0, t1, t2, t3, w_eff = _footprint_u(u_crn, ix, iy)
                iu0, iu1 = pf.bin_range(u_bnd_arr, t0, t3)
                if iu0 >= iu1 or w_eff <= 0:
                    continue

                # Flat detector: v = mag*z, with mag at the column centre
                p_c = pf.rot_p(x_arr[ix], y_arr[iy], cos_ang, sin_ang)
                o_c = pf.rot_o(x_arr[ix], y_arr[iy], cos_ang, sin_ang)
                mag = DSD/(DSO - o_c)
                u_c = mag*p_c

                for iz in range(nz):
                    if not bp and img[ix, iy, iz] == 0:
                        continue
                    v_min = mag*z_bnd_arr[iz]
                    v_max = mag*z_bnd_arr[iz + 1]
                    iv0, iv1 = pf.bin_range(v_bnd_arr, v_min, v_max)
                    if iv0 >= iv1:
                        continue
                    amp = d_pix*mag/(pf.cos_psi(u_c, mag*z_arr[iz], DSD)
                                     * w_eff)

                    if bp:
                        acc = 0.0
                        for iu in range(iu0, iu1):
                            ov_u = pf.trap_overlap(u_bnd_arr[iu],
                                                   u_bnd_arr[iu + 1],
                                                   t0, t1, t2, t3)
                            for iv in range(iv0, iv1):
                                acc += sino[ia, iu, iv]*ov_u*pf.overlap(
                                    v_min, v_max, v_bnd_arr[iv],
                                    v_bnd_arr[iv + 1])
                        img[ix, iy, iz] += acc*amp*scl
                    else:
                        val = img[ix, iy, iz]*amp*scl
                        for iu in range(iu0, iu1):
                            ov_u = val*pf.trap_overlap(u_bnd_arr[iu],
                                                       u_bnd_arr[iu + 1],
                                                       t0, t1, t2, t3)
                            for iv in range(iv0, iv1):
                                sino[ia, iu, iv] += ov_u*pf.overlap(
                                    v_min, v_max, v_bnd_arr[iv],
                                    v_bnd_arr[iv + 1])


def pd_fp_cone_3d(img, ang_arr, nu, nv, DSO, DSD, du=1.0, dv=1.0, su=0.0,
                  sv=0.0, d_pix=1.0):
    """
    Return the separable-footprint flat-panel cone-beam projection.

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

    Returns
    -------
    sino : (na, nu, nv) ndarray
        Bin-averaged line integrals (float32).
    """
    img, ang_arr, du, dv, su, sv, d_pix = pf.as_float32(
        img, ang_arr, du, dv, su, sv, d_pix)
    DSO, DSD = np.float64(DSO), np.float64(DSD)
    pf.check_fov(img.shape, d_pix, DSO)
    sino = np.zeros((ang_arr.size, nu, nv), dtype=np.float32)
    _pd_p_cone_3d(img, sino, ang_arr, DSO, DSD, du, dv, su, sv, d_pix,
                  False)
    return sino


def pd_bp_cone_3d(sino, ang_arr, img_shape, DSO, DSD, du=1.0, dv=1.0,
                  su=0.0, sv=0.0, d_pix=1.0, norm=True):
    """
    Return the separable-footprint cone-beam back projection.

    Parameters
    ----------
    sino : (na, nu, nv) array_like
        Sinogram.
    ang_arr : (na,) array_like
        Gantry angles [rad].
    img_shape : (nx, ny, nz) tuple of int
        Volume shape.
    DSO, DSD, du, dv, su, sv, d_pix : optional
        As in pd_fp_cone_3d.
    norm : bool, optional
        Scale by pf.bp_norm (True, default) or return the bare adjoint.

    Returns
    -------
    img : (nx, ny, nz) ndarray
        Back projection (float32).
    """
    sino, ang_arr, du, dv, su, sv, d_pix = pf.as_float32(
        sino, ang_arr, du, dv, su, sv, d_pix)
    DSO, DSD = np.float64(DSO), np.float64(DSD)
    pf.check_fov(img_shape, d_pix, DSO)
    img = np.zeros(img_shape, dtype=np.float32)
    _pd_p_cone_3d(img, sino, ang_arr, DSO, DSD, du, dv, su, sv, d_pix, True)
    if norm:
        img *= pf.bp_norm(ang_arr.size, d_pix, du, dv, 3)
    return img
