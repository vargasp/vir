"""
Distance-driven projector for the EGP pyramid detector
(PyramidDetectorGeom from pyrm_funcs): the translational square geometry
with area sources and detector gaps, plus conversions between the dd
layout and the hist_geant layout.

Moved out of vir.proj.dd in the 2026 reset because it needs the pyramid
project's geometry object. Put this file in the pyramid project. It uses
only vir.proj.pf from vir; the sinogram layout here is still
(nsrc_p, nsrc_z, nv, nu, 4), while vir.proj.dd.dd_fp_square returns
(4, nsrc_p, nsrc_z, nv, nu): np.moveaxis(sino, 4, 0) converts.
"""

import numpy as np

from vir.proj import pf
from vir.proj.pf import njit, prange


def _rows_3d(img):
    """Return img as (ny, nz, nx) and (nx, nz, ny), rows contiguous."""
    return (np.ascontiguousarray(img.transpose(1, 2, 0)),
            np.ascontiguousarray(img.transpose(0, 2, 1)))


# ----------------------------------------------------------------------------
# EGP detector geometry (PyramidDetectorGeom): translational square geometry
# with area sources and detector gaps.
#
# Differences from dd_fp_square / dd_bp_square:
#   * Sources are the translation bins of the geometry (g.BinsY along the
#     side, g.BinsZ in height), not a regular grid, and each one is an AREA
#     (nDetElements x nDetElements rear elements, 0.48 x 0.48 m), not a point.
#   * The detector bins are the front-minus-rear element offsets
#     (g.DetThetas along the side, g.DetPhis in height), relative to the source.
#   * For each (source bin, detector bin) only the rear elements whose front
#     element is valid (on active counters of the same container stack; see
#     PyramidDetectorGeom.element_mask_y/z) contribute. The shadow of a voxel
#     is averaged exactly over those rear positions: the overlap of the
#     detector bin with the shadow [a_l - m t, a_r - m t], integrated over the
#     valid source offsets t, has a closed form (piecewise quadratic).
#   * So the forward projection is the mean line integral over the valid
#     element pairs of each bin: the same quantity as the measured lengths
#     (sino_muons2lengths) and pym_sino. Bins with no valid pair are 0.
#
# Sides follow dd_fp_square / analytic_sino.square_rays: side k has its
# source at -DSO*n_k, n = [(-1,0), (0,-1), (1,0), (0,1)], and its p and u
# axes along s = [(0,1), (-1,0), (0,-1), (1,0)]; i.e. sides 0..3 are
# East, North, West, South. hist_to_dd/dd_to_hist convert from/to the
# hist_geant layout (961, 121, 360, 10, 4) with sides West, East, North,
# South in the global frame.
#
# sino layout: [nsrc_p, nsrc_z, nv, nu, 4] = [nBinsY, nBinsZ, nDetPhi, nDetTheta, 4]
# Image: img[ix, iy, iz], x and y centred on the pyramid axis, z from img_z0
# (default 0 = the pyramid base) upwards, voxel size d_pix [m].
# ----------------------------------------------------------------------------
@njit(fastmath=False, inline='always', cache=True)
def _ramp2(z):
    """R(z) = max(z, 0)^2 / 2 (antiderivative of max(z, 0))."""
    return 0.5*z*z if z > 0.0 else 0.0


@njit(fastmath=False, inline='always', cache=True)
def _src_overlap(a_l, a_r, b_l, b_r, m, runs, nrun, inv_len):
    """
    Overlap of the detector bin [b_l, b_r] with a voxel's shadow
    [a_l - m*t, a_r - m*t], averaged over the valid source offsets t
    (runs[k] = [t0, t1], k < nrun; inv_len = 1/total valid length).

    |[b_l,b_r] & [c_l,c_r]| = r(b_r-c_l) - r(b_r-c_r) - r(b_l-c_l) + r(b_l-c_r),
    r(z) = max(z,0); with c = a - tau, tau = m*t, each term integrates to
    R(z + m*t1) - R(z + m*t0).
    """
    z1 = np.float64(b_r) - a_l
    z2 = np.float64(b_r) - a_r
    z3 = np.float64(b_l) - a_l
    z4 = np.float64(b_l) - a_r
    acc = 0.0
    for k in range(nrun):
        t0 = m*np.float64(runs[k, 0])
        t1 = m*np.float64(runs[k, 1])
        acc += ((_ramp2(z1 + t1) - _ramp2(z1 + t0)) - (_ramp2(z2 + t1) - _ramp2(z2 + t0))
                - (_ramp2(z3 + t1) - _ramp2(z3 + t0)) + (_ramp2(z4 + t1) - _ramp2(z4 + t0)))
    return acc*inv_len/m


@njit(fastmath=True, parallel=True, cache=True)
def dd_fp_translational_det(sino, img_yrow, img_xrow, p_bnd_arr, o_arr, z_bnd_arr,
                            u_bnd_arr, v_bnd_arr, src_p_arr, src_z_arr,
                            runs_p, nrun_p, inv_len_p, runs_z, nrun_z, inv_len_z,
                            hw_p, hw_z, du, dv, DSO, DSD):
    """sino += A img (unweighted; see dd_fp_detector). hw_p, hw_z: half widths
    of the source bins [m]."""
    n_orth, nz, n_drv = img_yrow.shape
    nsrc_p, nsrc_z, nv, nu, _ = sino.shape
    inv_du = 1.0/du
    inv_dv = 1.0/dv
    u0 = u_bnd_arr[0]
    v0 = v_bnd_arr[0]
    mag_arr = DSD/(DSO - o_arr)

    for i_sp in prange(nsrc_p):            # each thread owns sino[i_sp]
        tmp_u = np.zeros((nu, 4), dtype=np.float64)
        iu_lo = nu
        iu_hi = 0
        sp = np.float64(src_p_arr[i_sp])

        for io in range(n_orth):
            mag = mag_arr[io]
            if mag <= 0.0:
                continue
            io_f = n_orth - 1 - io

            for iz in range(nz):
                for iu in range(iu_lo, iu_hi):
                    for k in range(4):
                        tmp_u[iu, k] = 0.0
                iu_lo = nu
                iu_hi = 0

                # Sweep along the side: shadow of each voxel, averaged over
                # the valid part of the source bin, on the u bins
                for ip in range(n_drv):
                    val0 = img_yrow[io, iz, ip]
                    val1 = img_xrow[io, iz, n_drv - 1 - ip]
                    val2 = img_yrow[io_f, iz, n_drv - 1 - ip]
                    val3 = img_xrow[io_f, iz, ip]
                    if val0 == 0.0 and val1 == 0.0 and val2 == 0.0 and val3 == 0.0:
                        continue
                    a_l = mag*(p_bnd_arr[ip] - sp)
                    a_r = mag*(p_bnd_arr[ip + 1] - sp)
                    iu_min = max(0, int(np.floor((a_l - mag*hw_p - u0)*inv_du)))
                    iu_max = min(nu, int(np.floor((a_r + mag*hw_p - u0)*inv_du)) + 1)
                    for iu in range(iu_min, iu_max):
                        nr = nrun_p[i_sp, iu]
                        if nr == 0:
                            continue
                        w = _src_overlap(a_l, a_r, u_bnd_arr[iu], u_bnd_arr[iu + 1],
                                         mag, runs_p[i_sp, iu], nr, inv_len_p[i_sp, iu])
                        if w <= 0.0:
                            continue
                        tmp_u[iu, 0] += val0*w
                        tmp_u[iu, 1] += val1*w
                        tmp_u[iu, 2] += val2*w
                        tmp_u[iu, 3] += val3*w
                        iu_lo = min(iu_lo, iu)
                        iu_hi = max(iu_hi, iu + 1)
                if iu_lo >= iu_hi:
                    continue

                # Spread over the source heights and v bins
                z_l = z_bnd_arr[iz]
                z_r = z_bnd_arr[iz + 1]
                for i_sz in range(nsrc_z):
                    c_l = mag*(z_l - src_z_arr[i_sz])
                    c_r = mag*(z_r - src_z_arr[i_sz])
                    iv_min = max(0, int(np.floor((c_l - mag*hw_z - v0)*inv_dv)))
                    iv_max = min(nv, int(np.floor((c_r + mag*hw_z - v0)*inv_dv)) + 1)
                    for iv in range(iv_min, iv_max):
                        nr = nrun_z[i_sz, iv]
                        if nr == 0:
                            continue
                        wv = _src_overlap(c_l, c_r, v_bnd_arr[iv], v_bnd_arr[iv + 1],
                                          mag, runs_z[i_sz, iv], nr, inv_len_z[i_sz, iv])
                        if wv <= 0.0:
                            continue
                        sino_blk = sino[i_sp, i_sz, iv]
                        for iu in range(iu_lo, iu_hi):
                            for k in range(4):
                                sino_blk[iu, k] += tmp_u[iu, k]*wv


@njit(fastmath=True, parallel=True, cache=True)
def dd_bp_translational_det(img_yrow, img_xrow, sino, p_bnd_arr, o_arr, z_bnd_arr,
                            u_bnd_arr, v_bnd_arr, src_p_arr, src_z_arr,
                            runs_p, nrun_p, inv_len_p, runs_z, nrun_z, inv_len_z,
                            hw_p, hw_z, du, dv, DSO, DSD):
    """img += A^T sino (unweighted; exact adjoint of dd_fp_translational_det)."""
    n_orth, nz, n_drv = img_yrow.shape
    nsrc_p, nsrc_z, nv, nu, _ = sino.shape
    inv_du = 1.0/du
    inv_dv = 1.0/dv
    u0 = u_bnd_arr[0]
    v0 = v_bnd_arr[0]
    mag_arr = DSD/(DSO - o_arr)

    # Slab io writes rows io and n_orth-1-io: give each thread a mirrored pair
    for i_pair in prange((n_orth + 1)//2):
        tmp_v = np.zeros((nu, 4), dtype=np.float64)
        for k_pair in range(2):
            i_lo = np.int64(i_pair)
            io = i_lo if k_pair == 0 else n_orth - 1 - i_lo
            if k_pair == 1 and io == i_lo:
                break
            mag = mag_arr[io]
            if mag <= 0.0:
                continue
            io_f = n_orth - 1 - io

            for i_sp in range(nsrc_p):
                sp = np.float64(src_p_arr[i_sp])
                for iz in range(nz):
                    z_l = z_bnd_arr[iz]
                    z_r = z_bnd_arr[iz + 1]
                    tmp_v[:, :] = 0.0
                    any_v = False
                    for i_sz in range(nsrc_z):
                        c_l = mag*(z_l - src_z_arr[i_sz])
                        c_r = mag*(z_r - src_z_arr[i_sz])
                        iv_min = max(0, int(np.floor((c_l - mag*hw_z - v0)*inv_dv)))
                        iv_max = min(nv, int(np.floor((c_r + mag*hw_z - v0)*inv_dv)) + 1)
                        for iv in range(iv_min, iv_max):
                            nr = nrun_z[i_sz, iv]
                            if nr == 0:
                                continue
                            wv = _src_overlap(c_l, c_r, v_bnd_arr[iv], v_bnd_arr[iv + 1],
                                              mag, runs_z[i_sz, iv], nr, inv_len_z[i_sz, iv])
                            if wv <= 0.0:
                                continue
                            any_v = True
                            sino_blk = sino[i_sp, i_sz, iv]
                            for iu in range(nu):
                                for k in range(4):
                                    tmp_v[iu, k] += sino_blk[iu, k]*wv
                    if not any_v:
                        continue

                    for ip in range(n_drv):
                        a_l = mag*(p_bnd_arr[ip] - sp)
                        a_r = mag*(p_bnd_arr[ip + 1] - sp)
                        iu_min = max(0, int(np.floor((a_l - mag*hw_p - u0)*inv_du)))
                        iu_max = min(nu, int(np.floor((a_r + mag*hw_p - u0)*inv_du)) + 1)
                        acc0 = 0.0
                        acc1 = 0.0
                        acc2 = 0.0
                        acc3 = 0.0
                        for iu in range(iu_min, iu_max):
                            nr = nrun_p[i_sp, iu]
                            if nr == 0:
                                continue
                            w = _src_overlap(a_l, a_r, u_bnd_arr[iu], u_bnd_arr[iu + 1],
                                             mag, runs_p[i_sp, iu], nr, inv_len_p[i_sp, iu])
                            if w <= 0.0:
                                continue
                            acc0 += tmp_v[iu, 0]*w
                            acc1 += tmp_v[iu, 1]*w
                            acc2 += tmp_v[iu, 2]*w
                            acc3 += tmp_v[iu, 3]*w
                        img_yrow[io, iz, ip] += acc0
                        img_xrow[io, iz, n_drv - 1 - ip] += acc1
                        img_yrow[io_f, iz, n_drv - 1 - ip] += acc2
                        img_xrow[io_f, iz, ip] += acc3


def _valid_runs(mask, offsets, d_el, kmax=4):
    """
    Runs of valid rear elements for every (source bin, detector bin).

    mask : (n_src, n_det, nE) bool (PyramidDetectorGeom.element_mask_y/z)
    offsets : (nE,) element centres relative to the source-bin centre [m]

    Returns runs (n_src, n_det, kmax, 2) [t0, t1] [m], nrun (n_src, n_det),
    inv_len (n_src, n_det) = 1/total valid length (0 where none).
    """
    n_src, n_det, nE = mask.shape
    pad = np.zeros((n_src, n_det, 1), dtype=np.int8)
    d = np.diff(np.concatenate([pad, mask.astype(np.int8), pad], axis=-1), axis=-1)
    sb, st, se = np.nonzero(d == 1)          # run starts (element index)
    eb, et, ee = np.nonzero(d == -1)         # run ends (exclusive), same order
    key = sb*n_det + st
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    rank = np.arange(key.size) - first[inv]
    if rank.size and rank.max() >= kmax:
        raise ValueError("more valid runs per bin than kmax")
    runs = np.zeros((n_src, n_det, kmax, 2), dtype=np.float32)
    runs[sb, st, rank, 0] = offsets[se] - 0.5*d_el
    runs[sb, st, rank, 1] = offsets[ee - 1] + 0.5*d_el
    nrun = np.zeros((n_src, n_det), dtype=np.int64)
    np.add.at(nrun, (sb, st), 1)
    n_valid = mask.sum(axis=-1)
    inv_len = np.where(n_valid > 0, 1.0/np.maximum(n_valid, 1)/d_el, 0.0).astype(np.float64)
    return runs, nrun, inv_len


def _det_grids(g, n, nz, d_pix, img_z0, iY, iZ):
    """Grids, valid-source runs and path-length weights for the detector geometry."""
    iY = np.arange(g.nBinsY) if iY is None else np.atleast_1d(iY)
    iZ = np.arange(g.nBinsZ) if iZ is None else np.atleast_1d(iZ)
    d_el = g.dDetElement
    p_bnd_arr = pf.boundspace(n, d_pix)
    o_arr = pf.censpace(n, d_pix)
    if img_z0 is None:                                   # centred, as dd_fp_square
        z_bnd_arr = pf.boundspace(nz, d_pix)
    else:
        z_bnd_arr = (img_z0 + d_pix*np.arange(nz + 1)).astype(np.float32)
    u_arr = np.asarray(g.DetThetas, dtype=np.float64)
    v_arr = np.asarray(g.DetPhis, dtype=np.float64)
    u_bnd_arr = np.append(u_arr - 0.5*d_el, u_arr[-1] + 0.5*d_el).astype(np.float32)
    v_bnd_arr = np.append(v_arr - 0.5*d_el, v_arr[-1] + 0.5*d_el).astype(np.float32)
    src_p_arr = np.asarray(g.BinsY, dtype=np.float32)[iY]
    src_z_arr = np.asarray(g.BinsZ, dtype=np.float32)[iZ]
    runs_p = _valid_runs(g.element_mask_y()[iY], np.asarray(g.DetElementsY), d_el)
    runs_z = _valid_runs(g.element_mask_z()[iZ], np.asarray(g.DetElementsZ), d_el)
    hw_p = 0.5*g.nDetElements*d_el
    hw_z = 0.5*g.nDetElements*d_el
    # Path length per slab d_pix/cos(psi), and the 1/(du dv) of the bin average
    DSD = g.det_to_det
    w_vu = np.sqrt(DSD**2 + u_arr[None, :]**2 + v_arr[:, None]**2)/DSD
    w_vu = (w_vu*d_pix/(d_el*d_el)).astype(np.float32)[:, :, None]
    grids = (p_bnd_arr, o_arr, z_bnd_arr, u_bnd_arr, v_bnd_arr, src_p_arr, src_z_arr,
             *runs_p, *runs_z, np.float64(hw_p), np.float64(hw_z),
             np.float64(d_el), np.float64(d_el), np.float64(-g.DetSrcX), np.float64(DSD))
    return grids, w_vu


def dd_valid_mask_detector(g, iY=None, iZ=None):
    """
    (nsrc_p, nsrc_z, nv, nu, 1) bool: bins with at least one valid element pair
    (the same on all four sides). Broadcasts against dd_fp_detector output.
    """
    iY = np.arange(g.nBinsY) if iY is None else np.atleast_1d(iY)
    iZ = np.arange(g.nBinsZ) if iZ is None else np.atleast_1d(iZ)
    vy = g.element_mask_y()[iY].any(axis=-1)          # (nY, nu)
    vz = g.element_mask_z()[iZ].any(axis=-1)          # (nZ, nv)
    return (vy[:, None, None, :] & vz[None, :, :, None])[..., None]


def _check_square_fov(img_shape, d_pix, g):
    """The image must lie inside the square of front banks (|x|, |y| < 139.165 m)."""
    half = 0.5*float(d_pix)*max(img_shape[0], img_shape[1])
    if half >= -g.DetTrgX:
        raise ValueError(f"Image half-width ({half:g} m) must be smaller than the distance "
                         f"to the front banks ({-g.DetTrgX:g} m)")


def _check_dd_layout(sino, g, iY, iZ):
    """Raise a clear error if sino is not in the dd detector layout."""
    nsp = g.nBinsY if iY is None else np.atleast_1d(iY).size
    nsz = g.nBinsZ if iZ is None else np.atleast_1d(iZ).size
    want = (nsp, nsz, g.nDetPhi, g.nDetTheta, 4)
    if tuple(sino.shape) == want:
        return
    if tuple(sino.shape) == (g.nDetTheta, g.nDetPhi, nsp, nsz, 4):
        raise ValueError(f"sino has the hist_geant layout {sino.shape}; convert it with "
                         f"hist_to_dd(sino) to the dd layout {want}")
    raise ValueError(f"sino shape {sino.shape} does not match the dd layout {want}")


def dd_fp_detector(img, g, d_pix=1.0, img_z0=0.0, iY=None, iZ=None):
    """
    Forward projection for the EGP detector (PyramidDetectorGeom).

    Parameters
    ----------
    img : (n, n, nz) array, img[ix, iy, iz]; x, y centred on the pyramid axis.
        For lengths, the image is the fraction of rock in each voxel.
    g : PyramidDetectorGeom
    d_pix : voxel size [m]
    img_z0 : height of the bottom of the image [m] (None: centred on z = 0,
        as dd_fp_square)
    iY, iZ : optional subsets of the source (translation) bins

    Returns
    -------
    sino : float32 (nsrc_p, nsrc_z, nv, nu, 4)
        Mean line integral over the valid element pairs of each bin; 0 where
        a bin has none (dd_valid_mask_detector).
    """
    n, ny, nz = img.shape
    if n != ny:
        raise ValueError("nx must equal ny")
    img, d_pix = pf.as_float32(img, d_pix)
    _check_square_fov(img.shape, d_pix, g)
    img_xrow, img_yrow = _rows_3d(img)
    grids, w_vu = _det_grids(g, n, nz, d_pix, img_z0, iY, iZ)
    nsp, nsz = grids[5].size, grids[6].size
    sino = np.zeros((nsp, nsz, g.nDetPhi, g.nDetTheta, 4), dtype=np.float32)
    dd_fp_translational_det(sino, img_yrow, img_xrow, *grids)
    sino *= w_vu
    return sino


def dd_bp_detector(sino, g, img_shape, d_pix=1.0, img_z0=0.0, iY=None, iZ=None,
                   norm=True):
    """
    Back projection for the EGP detector: exact adjoint of dd_fp_detector
    (with norm=False).

    NaN in sino (unmeasured bins) are treated as 0, so they do not
    contribute. For SIRT, also leave them out of the row/column sums
    (see below).

    Parameters
    ----------
    sino : (nsrc_p, nsrc_z, nv, nu, 4) dd layout = (nBinsY, nBinsZ, nDetPhi,
        nDetTheta, 4). Convert hist_geant sinograms with hist_to_dd first.
    img_shape : (n, n, nz)
    norm : scale as dd_bp_square (pf.bp_norm)

    SIRT with measured lengths
    --------------------------
        b = hist_to_dd(L_meas)                              # NaN where unmeasured
        W = np.isfinite(b) & dd_valid_mask_detector(g)
        b = np.where(W, b, 0.0).astype(np.float32)
        fp = lambda x: dd_fp_detector(x, g, d_pix, img_z0)
        bp = lambda s: dd_bp_detector(s, g, img_shape, d_pix, img_z0, norm=False)
        row = fp(np.ones(img_shape, np.float32))
        R = np.where(W & (row > 0), 1.0/np.maximum(row, 1e-12), 0.0)
        col = bp(W.astype(np.float32)*np.ones_like(b))
        C = np.where(col > 0, 1.0/np.maximum(col, 1e-12), 0.0)
        x = np.zeros(img_shape, np.float32)
        for it in range(n_iter):
            x += lam*C*bp(R*(b - fp(x)))
            np.clip(x, 0.0, None, out=x)
    """
    n, ny, nz = img_shape
    if n != ny:
        raise ValueError("nx must equal ny")
    d_pix = np.float32(d_pix)
    _check_dd_layout(sino, g, iY, iZ)
    _check_square_fov(img_shape, d_pix, g)
    grids, w_vu = _det_grids(g, n, nz, d_pix, img_z0, iY, iZ)
    sino_w = np.array(sino, dtype=np.float32, order='C', copy=True)     # one working copy
    np.nan_to_num(sino_w, copy=False)
    sino_w *= w_vu
    img_xrow = np.zeros((ny, nz, n), dtype=np.float32)
    img_yrow = np.zeros((n, nz, ny), dtype=np.float32)
    dd_bp_translational_det(img_yrow, img_xrow, sino_w, *grids)
    img = img_xrow.transpose(2, 0, 1) + img_yrow.transpose(0, 2, 1)
    if norm:
        nsp, nsz = grids[5].size, grids[6].size
        img *= pf.bp_norm(4*nsp*nsz, d_pix, g.dDetElement, g.dDetElement, 3)
    return np.ascontiguousarray(img)


def hist_to_dd(sino_hist):
    """
    hist_geant layout (nT, nP, nY, nZ, 4), sides W, E, N, S in the global
    frame (local_frame=False) -> dd layout (nY, nZ, nP, nT, 4), sides E, N, W, S.

    The North and West sides run the other way along the side in the dd
    frame, so their translation and theta axes are reversed (BinsY and
    DetThetas are symmetric).
    """
    h = np.asarray(sino_hist).transpose(2, 3, 1, 0, 4)
    out = np.empty(h.shape, dtype=h.dtype)
    out[..., 0] = h[..., 1]                     # East
    out[..., 1] = h[::-1, :, :, ::-1, 2]        # North
    out[..., 2] = h[::-1, :, :, ::-1, 0]        # West
    out[..., 3] = h[..., 3]                     # South
    return out


def dd_to_hist(sino_dd):
    """Inverse of hist_to_dd."""
    d = np.asarray(sino_dd)
    out = np.empty(d.shape, dtype=d.dtype)
    out[..., 1] = d[..., 0]
    out[..., 2] = d[::-1, :, :, ::-1, 1]
    out[..., 0] = d[::-1, :, :, ::-1, 2]
    out[..., 3] = d[..., 3]
    return out.transpose(3, 2, 0, 1, 4)