"""
Ray-driven projectors: one ray per detector bin, traced through the image
with Amanatides-Woo stepping (exact intersection lengths) or with Joseph
sampling (bi/trilinear interpolation at uniform steps).

Geometries: 2-D parallel and fan beam, 3-D circular cone beam, and the
translational square geometry (four sides, sources moved along each side
and in z, detector fixed to its source).

Variables
---------
Stems and affixes follow the package variable library and vir.proj.pf.
Symbols used only here:

    joseph            bool      Joseph interpolation instead of exact
                                Amanatides-Woo lengths
    s_val             float     sinogram value scattered along a ray (bp)
    n_side            int       sides of the square geometry (4)
    nsrc_p, nsrc_z    int       source positions along a side and in z
    dsrc_p, dsrc_z    float     source spacing [length]
    ssrc_p, ssrc_z    float     source shift [length]

Conventions
-----------
As in vir.proj.pf. rd samples the line integral at each bin centre. With
joseph=True, forward and back projection use the same interpolation
weights with zero padding, so they are exact adjoints.

Square geometry: side k has its source at -DSO*n_k + p*s_k + z*e_z with
inward normals n = (-1, 0), (0, -1), (1, 0), (0, 1) and side directions
s = (0, 1), (-1, 0), (0, -1), (1, 0). Its detector point (u, v) sits at
the source + DSD*n_k + u*s_k + v*e_z. Sinograms are
(4, nsrc_p, nsrc_z, nu, nv).
"""

import numpy as np

from vir.proj import pf
from vir.proj.pf import njit

# Joseph sampling step as a fraction of d_pix. The step actually used is
# shortened so a whole number of samples spans the ray segment.
JOSEPH_STEP = np.float32(0.5)

# Square geometry: inward normal (towards the detector) and direction
# along the side, for sides 0 to 3
_SIDE_NORM_X = np.array([-1.0, 0.0, 1.0, 0.0], dtype=np.float32)
_SIDE_NORM_Y = np.array([0.0, -1.0, 0.0, 1.0], dtype=np.float32)
_SIDE_DIR_X = np.array([0.0, -1.0, 0.0, 1.0], dtype=np.float32)
_SIDE_DIR_Y = np.array([1.0, 0.0, -1.0, 0.0], dtype=np.float32)


# ----------------------------------------------------------------------------
# Amanatides-Woo traversal (fp: return the sum, bp: scatter s_val)
# ----------------------------------------------------------------------------
@njit(fastmath=True, inline='always', cache=True)
def _aw_traverse_2d(img, s_val, t_entry, t_exit, tx_next, ty_next,
                    tx_step, ty_step, ix, iy, ix_dir, iy_dir, bp):
    """Walk one ray through a 2-D image (Amanatides-Woo)."""
    nx, ny = img.shape
    tx_next = max(tx_next, t_entry)
    ty_next = max(ty_next, t_entry)

    acc = np.float32(0.0)
    t = t_entry
    while t < t_exit:
        if ix < 0 or ix >= nx or iy < 0 or iy >= ny:
            break
        if tx_next <= ty_next:
            t_next = min(tx_next, t_exit)
            seg = t_next - t
            if bp:
                img[ix, iy] += s_val*seg
            else:
                acc += img[ix, iy]*seg
            tx_next += tx_step
            ix += ix_dir
        else:
            t_next = min(ty_next, t_exit)
            seg = t_next - t
            if bp:
                img[ix, iy] += s_val*seg
            else:
                acc += img[ix, iy]*seg
            ty_next += ty_step
            iy += iy_dir
        t = t_next
    return acc


@njit(fastmath=True, inline='always', cache=True)
def _aw_traverse_3d(img, s_val, t_entry, t_exit, tx_next, ty_next, tz_next,
                    tx_step, ty_step, tz_step, ix, iy, iz,
                    ix_dir, iy_dir, iz_dir, bp):
    """Walk one ray through a 3-D image (Amanatides-Woo)."""
    nx, ny, nz = img.shape
    tx_next = max(tx_next, t_entry)
    ty_next = max(ty_next, t_entry)
    tz_next = max(tz_next, t_entry)

    acc = np.float32(0.0)
    t = t_entry
    while t < t_exit:
        if ix < 0 or iy < 0 or iz < 0 or ix >= nx or iy >= ny or iz >= nz:
            break
        if tx_next <= ty_next and tx_next <= tz_next:
            t_next = min(tx_next, t_exit)
            i_axis = 0
        elif ty_next <= tz_next:
            t_next = min(ty_next, t_exit)
            i_axis = 1
        else:
            t_next = min(tz_next, t_exit)
            i_axis = 2

        seg = t_next - t
        if bp:
            img[ix, iy, iz] += s_val*seg
        else:
            acc += img[ix, iy, iz]*seg

        if i_axis == 0:
            tx_next += tx_step
            ix += ix_dir
        elif i_axis == 1:
            ty_next += ty_step
            iy += iy_dir
        else:
            tz_next += tz_step
            iz += iz_dir
        t = t_next
    return acc


# ----------------------------------------------------------------------------
# Joseph sampling. fp (gather) and bp (scatter) use the same bi/trilinear
# weights with zero padding outside the voxel-centre grid, so they are
# exact adjoints.
# ----------------------------------------------------------------------------
@njit(fastmath=True, inline='always', cache=True)
def _joseph_2d(img, s_val, t_entry, t_exit, r_x_org, r_y_org,
               r_x_hat, r_y_hat, x_c0, y_c0, d_pix, bp):
    """Sample one ray through a 2-D image (bilinear)."""
    nx, ny = img.shape
    inv_d_pix = 1.0/d_pix
    t_len = t_exit - t_entry
    n_smp = max(int(np.ceil(t_len/(JOSEPH_STEP*d_pix))), 1)
    t_step = t_len/n_smp

    acc = np.float32(0.0)
    for i_smp in range(n_smp):
        t = t_entry + (i_smp + 0.5)*t_step
        fx = (r_x_org + t*r_x_hat - x_c0)*inv_d_pix
        fy = (r_y_org + t*r_y_hat - y_c0)*inv_d_pix
        ix = int(np.floor(fx))
        iy = int(np.floor(fy))
        dx = fx - ix
        dy = fy - iy
        for jx in range(2):
            kx = ix + jx
            if kx < 0 or kx >= nx:
                continue
            wx = dx if jx else 1.0 - dx
            for jy in range(2):
                ky = iy + jy
                if ky < 0 or ky >= ny:
                    continue
                w = wx*(dy if jy else 1.0 - dy)*t_step
                if bp:
                    img[kx, ky] += s_val*w
                else:
                    acc += img[kx, ky]*w
    return acc


@njit(fastmath=True, inline='always', cache=True)
def _joseph_3d(img, s_val, t_entry, t_exit, r_x_org, r_y_org, r_z_org,
               r_x_hat, r_y_hat, r_z_hat, x_c0, y_c0, z_c0, d_pix, bp):
    """Sample one ray through a 3-D image (trilinear)."""
    nx, ny, nz = img.shape
    inv_d_pix = 1.0/d_pix
    t_len = t_exit - t_entry
    n_smp = max(int(np.ceil(t_len/(JOSEPH_STEP*d_pix))), 1)
    t_step = t_len/n_smp

    acc = np.float32(0.0)
    for i_smp in range(n_smp):
        t = t_entry + (i_smp + 0.5)*t_step
        fx = (r_x_org + t*r_x_hat - x_c0)*inv_d_pix
        fy = (r_y_org + t*r_y_hat - y_c0)*inv_d_pix
        fz = (r_z_org + t*r_z_hat - z_c0)*inv_d_pix
        ix = int(np.floor(fx))
        iy = int(np.floor(fy))
        iz = int(np.floor(fz))
        dx = fx - ix
        dy = fy - iy
        dz = fz - iz
        for jx in range(2):
            kx = ix + jx
            if kx < 0 or kx >= nx:
                continue
            wx = dx if jx else 1.0 - dx
            for jy in range(2):
                ky = iy + jy
                if ky < 0 or ky >= ny:
                    continue
                wxy = wx*(dy if jy else 1.0 - dy)
                for jz in range(2):
                    kz = iz + jz
                    if kz < 0 or kz >= nz:
                        continue
                    w = wxy*(dz if jz else 1.0 - dz)*t_step
                    if bp:
                        img[kx, ky, kz] += s_val*w
                    else:
                        acc += img[kx, ky, kz]*w
    return acc


# ----------------------------------------------------------------------------
# One ray: clip to the image, then walk or sample it
# ----------------------------------------------------------------------------
@njit(fastmath=True, inline='always', cache=True)
def _ray_2d(img, s_val, r_x_org, r_y_org, r_x_hat, r_y_hat,
            x_min, x_max, y_min, y_max, d_pix, joseph, bp):
    """Project or back-project one ray through a 2-D image."""
    nx, ny = img.shape
    tx_entry, tx_exit = pf.intersect_slab(r_x_org, r_x_hat, x_min, x_max)
    ty_entry, ty_exit = pf.intersect_slab(r_y_org, r_y_hat, y_min, y_max)
    t_entry = max(tx_entry, ty_entry)
    t_exit = min(tx_exit, ty_exit)
    if t_exit <= t_entry:
        return np.float32(0.0)

    if joseph:
        return _joseph_2d(img, s_val, t_entry, t_exit, r_x_org, r_y_org,
                          r_x_hat, r_y_hat, x_min + 0.5*d_pix,
                          y_min + 0.5*d_pix, d_pix, bp)

    ix = pf.entry_index(r_x_org, r_x_hat, t_entry, x_min, d_pix, nx)
    iy = pf.entry_index(r_y_org, r_y_hat, t_entry, y_min, d_pix, ny)
    ix_dir, tx_step, tx_next = pf.step_init(r_x_org, r_x_hat, ix, x_min,
                                            d_pix)
    iy_dir, ty_step, ty_next = pf.step_init(r_y_org, r_y_hat, iy, y_min,
                                            d_pix)
    return _aw_traverse_2d(img, s_val, t_entry, t_exit, tx_next, ty_next,
                           tx_step, ty_step, ix, iy, ix_dir, iy_dir, bp)


@njit(fastmath=True, inline='always', cache=True)
def _ray_3d(img, s_val, r_x_org, r_y_org, r_z_org, r_x_hat, r_y_hat,
            r_z_hat, x_min, x_max, y_min, y_max, z_min, z_max, d_pix,
            joseph, bp):
    """Project or back-project one ray through a 3-D image."""
    nx, ny, nz = img.shape
    tx_entry, tx_exit = pf.intersect_slab(r_x_org, r_x_hat, x_min, x_max)
    ty_entry, ty_exit = pf.intersect_slab(r_y_org, r_y_hat, y_min, y_max)
    tz_entry, tz_exit = pf.intersect_slab(r_z_org, r_z_hat, z_min, z_max)
    t_entry = max(tx_entry, ty_entry, tz_entry)
    t_exit = min(tx_exit, ty_exit, tz_exit)
    if t_exit <= t_entry:
        return np.float32(0.0)

    if joseph:
        return _joseph_3d(img, s_val, t_entry, t_exit,
                          r_x_org, r_y_org, r_z_org,
                          r_x_hat, r_y_hat, r_z_hat,
                          x_min + 0.5*d_pix, y_min + 0.5*d_pix,
                          z_min + 0.5*d_pix, d_pix, bp)

    ix = pf.entry_index(r_x_org, r_x_hat, t_entry, x_min, d_pix, nx)
    iy = pf.entry_index(r_y_org, r_y_hat, t_entry, y_min, d_pix, ny)
    iz = pf.entry_index(r_z_org, r_z_hat, t_entry, z_min, d_pix, nz)
    ix_dir, tx_step, tx_next = pf.step_init(r_x_org, r_x_hat, ix, x_min,
                                            d_pix)
    iy_dir, ty_step, ty_next = pf.step_init(r_y_org, r_y_hat, iy, y_min,
                                            d_pix)
    iz_dir, tz_step, tz_next = pf.step_init(r_z_org, r_z_hat, iz, z_min,
                                            d_pix)
    return _aw_traverse_3d(img, s_val, t_entry, t_exit,
                           tx_next, ty_next, tz_next,
                           tx_step, ty_step, tz_step,
                           ix, iy, iz, ix_dir, iy_dir, iz_dir, bp)


# ----------------------------------------------------------------------------
# 2-D parallel and fan beam
# ----------------------------------------------------------------------------
@njit(fastmath=True, cache=True)
def _rd_p_2d(img, sino, ang_arr, DSO, DSD, du, su, d_pix, fan, joseph,
             bp):
    """fp: sino[ia, iu] = line integral. bp: img += A^T sino (in place)."""
    nx, ny = img.shape
    na, nu = sino.shape

    x_min = -0.5*nx*d_pix
    y_min = -0.5*ny*d_pix
    u_arr = pf.det_censpace(nu, du, su)

    for ia in range(na):
        cos_ang = np.cos(ang_arr[ia])
        sin_ang = np.sin(ang_arr[ia])
        for iu in range(nu):
            if fan:
                r_x_org, r_y_org, _, r_x_hat, r_y_hat, _ = pf.ray_cone_3d(
                    cos_ang, sin_ang, u_arr[iu], np.float32(0.0), DSO, DSD)
            else:
                r_x_org, r_y_org, r_x_hat, r_y_hat = pf.ray_par_2d(
                    cos_ang, sin_ang, u_arr[iu])

            val = _ray_2d(img, sino[ia, iu], r_x_org, r_y_org, r_x_hat,
                          r_y_hat, x_min, -x_min, y_min, -y_min, d_pix,
                          joseph, bp)
            if not bp:
                sino[ia, iu] = val


def _fp_2d(img, ang_arr, nu, DSO, DSD, du, su, d_pix, fan, joseph):
    """Convert inputs and run the 2-D forward kernel."""
    img, ang_arr, du, su, d_pix = pf.as_float32(img, ang_arr, du, su,
                                                d_pix)
    DSO, DSD = np.float64(DSO), np.float64(DSD)
    if fan:
        pf.check_fov(img.shape, d_pix, DSO)
    sino = np.zeros((ang_arr.size, nu), dtype=np.float32)
    _rd_p_2d(img, sino, ang_arr, DSO, DSD, du, su, d_pix, fan, joseph,
             False)
    return sino


def _bp_2d(sino, ang_arr, img_shape, DSO, DSD, du, su, d_pix, fan, joseph,
           norm):
    """Convert inputs and run the 2-D back-projection kernel."""
    sino, ang_arr, du, su, d_pix = pf.as_float32(sino, ang_arr, du, su,
                                                 d_pix)
    DSO, DSD = np.float64(DSO), np.float64(DSD)
    if fan:
        pf.check_fov(img_shape, d_pix, DSO)
    img = np.zeros(img_shape, dtype=np.float32)
    _rd_p_2d(img, sino, ang_arr, DSO, DSD, du, su, d_pix, fan, joseph, True)
    if norm:
        img *= pf.bp_norm(ang_arr.size, d_pix, du)
    return img


def rd_fp_par_2d(img, ang_arr, nu, du=1.0, su=0.0, d_pix=1.0,
                 joseph=False):
    """
    Return the ray-driven parallel-beam projection of a 2-D image.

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
    joseph : bool, optional
        Joseph interpolation instead of exact lengths. Default is False.

    Returns
    -------
    sino : (na, nu) ndarray
        Line integrals at the bin centres (float32).
    """
    return _fp_2d(img, ang_arr, nu, 1.0, 1.0, du, su, d_pix, False, joseph)


def rd_bp_par_2d(sino, ang_arr, img_shape, du=1.0, su=0.0, d_pix=1.0,
                 joseph=False, norm=True):
    """
    Return the ray-driven parallel-beam back projection of a sinogram.

    Parameters
    ----------
    sino : (na, nu) array_like
        Sinogram.
    ang_arr : (na,) array_like
        Gantry angles [rad].
    img_shape : (nx, ny) tuple of int
        Image shape.
    du, su, d_pix, joseph : optional
        As in rd_fp_par_2d.
    norm : bool, optional
        Scale by pf.bp_norm (True, default) or return the bare adjoint.

    Returns
    -------
    img : (nx, ny) ndarray
        Back projection (float32).
    """
    return _bp_2d(sino, ang_arr, img_shape, 1.0, 1.0, du, su, d_pix, False,
                  joseph, norm)


def rd_fp_fan_2d(img, ang_arr, nu, DSO, DSD, du=1.0, su=0.0, d_pix=1.0,
                 joseph=False):
    """
    Return the ray-driven flat-detector fan-beam projection of an image.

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
    du, su, d_pix, joseph : optional
        As in rd_fp_par_2d.

    Returns
    -------
    sino : (na, nu) ndarray
        Line integrals at the bin centres (float32).

    Raises
    ------
    ValueError
        If the image does not fit inside the source circle.
    """
    return _fp_2d(img, ang_arr, nu, DSO, DSD, du, su, d_pix, True, joseph)


def rd_bp_fan_2d(sino, ang_arr, img_shape, DSO, DSD, du=1.0, su=0.0,
                 d_pix=1.0, joseph=False, norm=True):
    """
    Return the ray-driven fan-beam back projection of a sinogram.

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
    du, su, d_pix, joseph, norm : optional
        As in rd_bp_par_2d.

    Returns
    -------
    img : (nx, ny) ndarray
        Back projection (float32).
    """
    return _bp_2d(sino, ang_arr, img_shape, DSO, DSD, du, su, d_pix, True,
                  joseph, norm)


# ----------------------------------------------------------------------------
# 3-D circular cone beam
# ----------------------------------------------------------------------------
@njit(fastmath=True, cache=True)
def _rd_p_cone_3d(img, sino, ang_arr, DSO, DSD, du, dv, su, sv, d_pix,
                  joseph, bp):
    """fp: sino[ia, iu, iv] = line integral. bp: img += A^T sino."""
    nx, ny, nz = img.shape
    na, nu, nv = sino.shape

    x_min = -0.5*nx*d_pix
    y_min = -0.5*ny*d_pix
    z_min = -0.5*nz*d_pix
    u_arr = pf.det_censpace(nu, du, su)
    v_arr = pf.det_censpace(nv, dv, sv)

    for ia in range(na):
        cos_ang = np.cos(ang_arr[ia])
        sin_ang = np.sin(ang_arr[ia])
        for iu in range(nu):
            for iv in range(nv):
                r_x_org, r_y_org, r_z_org, r_x_hat, r_y_hat, r_z_hat = \
                    pf.ray_cone_3d(cos_ang, sin_ang, u_arr[iu], v_arr[iv],
                                   DSO, DSD)
                val = _ray_3d(img, sino[ia, iu, iv],
                              r_x_org, r_y_org, r_z_org,
                              r_x_hat, r_y_hat, r_z_hat,
                              x_min, -x_min, y_min, -y_min, z_min, -z_min,
                              d_pix, joseph, bp)
                if not bp:
                    sino[ia, iu, iv] = val


def rd_fp_cone_3d(img, ang_arr, nu, nv, DSO, DSD, du=1.0, dv=1.0, su=0.0,
                  sv=0.0, d_pix=1.0, joseph=False):
    """
    Return the ray-driven flat-panel cone-beam projection of a volume.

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
    joseph : bool, optional
        Joseph interpolation instead of exact lengths. Default is False.

    Returns
    -------
    sino : (na, nu, nv) ndarray
        Line integrals at the bin centres (float32).
    """
    img, ang_arr, du, dv, su, sv, d_pix = pf.as_float32(
        img, ang_arr, du, dv, su, sv, d_pix)
    DSO, DSD = np.float64(DSO), np.float64(DSD)
    pf.check_fov(img.shape, d_pix, DSO)
    sino = np.zeros((ang_arr.size, nu, nv), dtype=np.float32)
    _rd_p_cone_3d(img, sino, ang_arr, DSO, DSD, du, dv, su, sv, d_pix,
                  joseph, False)
    return sino


def rd_bp_cone_3d(sino, ang_arr, img_shape, DSO, DSD, du=1.0, dv=1.0,
                  su=0.0, sv=0.0, d_pix=1.0, joseph=False, norm=True):
    """
    Return the ray-driven cone-beam back projection of a sinogram.

    Parameters
    ----------
    sino : (na, nu, nv) array_like
        Sinogram.
    ang_arr : (na,) array_like
        Gantry angles [rad].
    img_shape : (nx, ny, nz) tuple of int
        Volume shape.
    DSO, DSD, du, dv, su, sv, d_pix, joseph : optional
        As in rd_fp_cone_3d.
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
    _rd_p_cone_3d(img, sino, ang_arr, DSO, DSD, du, dv, su, sv, d_pix,
                  joseph, True)
    if norm:
        img *= pf.bp_norm(ang_arr.size, d_pix, du, dv, 3)
    return img


# ----------------------------------------------------------------------------
# Translational square geometry, sinogram (4, nsrc_p, nsrc_z, nu, nv)
# ----------------------------------------------------------------------------
@njit(fastmath=True, cache=True)
def _rd_p_square(img, sino, DSO, DSD, du, dv, dsrc_p, dsrc_z, su, sv,
                 ssrc_p, ssrc_z, d_pix, joseph, bp):
    """fp or bp for the square geometry (in place)."""
    nx, ny, nz = img.shape
    n_side, nsrc_p, nsrc_z, nu, nv = sino.shape

    x_min = -0.5*nx*d_pix
    y_min = -0.5*ny*d_pix
    z_min = -0.5*nz*d_pix
    u_arr = pf.det_censpace(nu, du, su)
    v_arr = pf.det_censpace(nv, dv, sv)
    src_p_arr = pf.censpace(nsrc_p, dsrc_p, ssrc_p)
    src_z_arr = pf.censpace(nsrc_z, dsrc_z, ssrc_z)

    for i_side in range(n_side):
        norm_x = _SIDE_NORM_X[i_side]
        norm_y = _SIDE_NORM_Y[i_side]
        side_x = _SIDE_DIR_X[i_side]
        side_y = _SIDE_DIR_Y[i_side]

        for iu in range(nu):
            # The detector moves with the source, so the ray direction
            # depends only on (u, v)
            r_x_vec = DSD*norm_x + u_arr[iu]*side_x
            r_y_vec = DSD*norm_y + u_arr[iu]*side_y
            for iv in range(nv):
                r_z_vec = v_arr[iv]
                inv_len = 1.0/np.sqrt(r_x_vec*r_x_vec + r_y_vec*r_y_vec
                                      + r_z_vec*r_z_vec)
                r_x_hat = r_x_vec*inv_len
                r_y_hat = r_y_vec*inv_len
                r_z_hat = r_z_vec*inv_len

                for i_sp in range(nsrc_p):
                    r_x_org = -DSO*norm_x + src_p_arr[i_sp]*side_x
                    r_y_org = -DSO*norm_y + src_p_arr[i_sp]*side_y
                    for i_sz in range(nsrc_z):
                        val = _ray_3d(img, sino[i_side, i_sp, i_sz, iu, iv],
                                      r_x_org, r_y_org, src_z_arr[i_sz],
                                      r_x_hat, r_y_hat, r_z_hat,
                                      x_min, -x_min, y_min, -y_min,
                                      z_min, -z_min, d_pix, joseph, bp)
                        if not bp:
                            sino[i_side, i_sp, i_sz, iu, iv] = val


def rd_fp_square(img, nu, nv, nsrc_p, nsrc_z, DSO, DSD, du=1.0, dv=1.0,
                 dsrc_p=1.0, dsrc_z=1.0, su=0.0, sv=0.0, ssrc_p=0.0,
                 ssrc_z=0.0, d_pix=1.0, joseph=False):
    """
    Return the ray-driven projection of a volume in the square geometry.

    Parameters
    ----------
    img : (nx, ny, nz) array_like
        Volume, centred on the origin.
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
    joseph : bool, optional
        Joseph interpolation instead of exact lengths. Default is False.

    Returns
    -------
    sino : (4, nsrc_p, nsrc_z, nu, nv) ndarray
        Line integrals at the bin centres (float32).
    """
    img, du, dv, dsrc_p, dsrc_z, su, sv, ssrc_p, ssrc_z, d_pix = \
        pf.as_float32(img, du, dv, dsrc_p, dsrc_z, su, sv, ssrc_p, ssrc_z,
                      d_pix)
    DSO, DSD = np.float64(DSO), np.float64(DSD)
    sino = np.zeros((4, nsrc_p, nsrc_z, nu, nv), dtype=np.float32)
    _rd_p_square(img, sino, DSO, DSD, du, dv, dsrc_p, dsrc_z, su, sv,
                 ssrc_p, ssrc_z, d_pix, joseph, False)
    return sino


def rd_bp_square(sino, img_shape, DSO, DSD, du=1.0, dv=1.0, dsrc_p=1.0,
                 dsrc_z=1.0, su=0.0, sv=0.0, ssrc_p=0.0, ssrc_z=0.0,
                 d_pix=1.0, joseph=False, norm=True):
    """
    Return the ray-driven back projection in the square geometry.

    Parameters
    ----------
    sino : (4, nsrc_p, nsrc_z, nu, nv) array_like
        Sinogram.
    img_shape : (nx, ny, nz) tuple of int
        Volume shape.
    DSO, DSD, du, dv, dsrc_p, dsrc_z, su, sv, ssrc_p, ssrc_z, d_pix, \
joseph : optional
        As in rd_fp_square.
    norm : bool, optional
        Scale by pf.bp_norm with 4*nsrc_p*nsrc_z views (True, default) or
        return the bare adjoint.

    Returns
    -------
    img : (nx, ny, nz) ndarray
        Back projection (float32).
    """
    sino, du, dv, dsrc_p, dsrc_z, su, sv, ssrc_p, ssrc_z, d_pix = \
        pf.as_float32(sino, du, dv, dsrc_p, dsrc_z, su, sv, ssrc_p, ssrc_z,
                      d_pix)
    DSO, DSD = np.float64(DSO), np.float64(DSD)
    img = np.zeros(img_shape, dtype=np.float32)
    _rd_p_square(img, sino, DSO, DSD, du, dv, dsrc_p, dsrc_z, su, sv,
                 ssrc_p, ssrc_z, d_pix, joseph, True)
    if norm:
        n_view = 4*sino.shape[1]*sino.shape[2]
        img *= pf.bp_norm(n_view, d_pix, du, dv, 3)
    return img
