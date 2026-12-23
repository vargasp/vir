"""
Filtered back projection in the vir.proj geometry: parallel beam, fan beam
on a flat or curved (equiangular) detector, and FDK for circular cone
beam on a flat panel.

Variables
---------
Stems and affixes follow the package variable library (sino, ang_arr, na,
nu, nv, du, dv, su, sv, d_pix, DSO, DSD, p, o). Symbols used only here:

    s, t              float     detector coordinates scaled to the
                                isocentre, s = u*DSO/DSD [length]
    gamma             float     fan angle of a ray [rad] (curved detector)
    U                 (...)     (DSO - o)/DSO, distance weight of a voxel
    q                 (nu,) or (nu, nv)  one filtered view
    filter_type, cutoff         as in vir.recon.filtration

Conventions
-----------
Geometry, image and sinogram layout are those of vir.proj.pf. A curved
detector has its bins on an arc of radius DSD about the source, bin iu at
fan angle gamma = (iu - (nu - 1)/2 + su)*du/DSD.

The algorithms are those of Kak and Slaney (ch. 3) with weights:
    parallel  f = pi/(2 na) sum_views Q(p)
    flat fan  f = pi/(2 na) sum_views Q(s')/U^2,   s' = DSO*p/(DSO - o)
    curved    f = pi/(2 na) sum_views Q(gamma')/L^2, L^2 = (DSO - o)^2 +
                p^2, gamma' = atan(p/(DSO - o)), and the weighted views
                are multiplied by DSO*cos(gamma) before filtering
    FDK       as flat fan, with the cone weight DSO/sqrt(DSO^2 + s^2 +
                t^2) and t' = DSO*z/(DSO - o)
where Q is the view filtered by vir.recon.filtration.filter_sino.
Parallel beam needs pi or 2*pi coverage; fan beam and FDK need 2*pi (no
short-scan weights). Back projection interpolates linearly between bins;
values outside the detector count as 0. Results are float32.
"""

import warnings

import numpy as np
from scipy.ndimage import map_coordinates

from vir.core import censpace
from vir.recon.filtration import filter_sino


def _image_grid(img_shape, d_pix):
    """Return voxel-centre coordinates broadcast to img_shape."""
    axes = [censpace(n, d_pix) for n in img_shape]
    return np.meshgrid(*axes, indexing='ij')


def _check_coverage(ang_arr, full):
    """Warn unless the angles cover pi (full=False) or 2*pi (full=True)."""
    na = ang_arr.size
    if na < 2:
        return
    d_ang = np.abs(np.median(np.diff(ang_arr)))
    coverage = d_ang*na
    need = 2*np.pi if full else np.pi
    if coverage < need - 0.5*d_ang:
        warnings.warn(f"angles cover {coverage:.3f} rad; this FBP needs "
                      f"{need:.3f} rad (no short-scan weights)",
                      stacklevel=3)


def fbp_par_2d(sino, ang_arr, img_shape, du=1.0, su=0.0, d_pix=1.0,
               filter_type="ramp", cutoff=0.5):
    """
    Return the parallel-beam filtered back projection of a sinogram.

    Parameters
    ----------
    sino : (na, nu) array_like
        Line integrals.
    ang_arr : (na,) array_like
        Gantry angles [rad], evenly spaced over pi or 2*pi.
    img_shape : (nx, ny) tuple of int
        Image shape.
    du : float, optional
        Bin size [length]. Default is 1.
    su : float, optional
        Detector shift [bins]. Default is 0.
    d_pix : float, optional
        Pixel size [length]. Default is 1.
    filter_type : str, optional
        Window (vir.recon.filtration.window_filter). Default is "ramp".
    cutoff : float, optional
        Cutoff as a fraction of 1/du. Default is 0.5 (Nyquist).

    Returns
    -------
    img : (nx, ny) ndarray
        Reconstruction [value] (float32).
    """
    sino = np.asarray(sino, dtype=float)
    ang_arr = np.asarray(ang_arr, dtype=float)
    _check_coverage(ang_arr, full=False)
    u_arr = censpace(sino.shape[1], du, su*du)
    q_arr = filter_sino(sino, du, filter_type, cutoff)

    x, y = _image_grid(img_shape, d_pix)
    img = np.zeros(img_shape)
    for ang, q in zip(ang_arr, q_arr):
        p = -np.sin(ang)*x + np.cos(ang)*y
        img += np.interp(p, u_arr, q, left=0.0, right=0.0)
    return (np.pi/(2*ang_arr.size)*img).astype(np.float32)


def fbp_fan_2d(sino, ang_arr, img_shape, DSO, DSD, du=1.0, su=0.0,
               d_pix=1.0, filter_type="ramp", cutoff=0.5, curved=False):
    """
    Return the fan-beam filtered back projection of a sinogram.

    Parameters
    ----------
    sino : (na, nu) array_like
        Line integrals.
    ang_arr : (na,) array_like
        Gantry angles [rad], evenly spaced over 2*pi.
    img_shape : (nx, ny) tuple of int
        Image shape.
    DSO, DSD : float
        Source-to-isocentre and source-to-detector distances [length].
    du : float, optional
        Bin size on the detector [length]; on a curved detector the arc
        length, so bins are du/DSD apart in angle. Default is 1.
    su : float, optional
        Detector shift [bins]. Default is 0.
    d_pix : float, optional
        Pixel size [length]. Default is 1.
    filter_type, cutoff : optional
        As in fbp_par_2d.
    curved : bool, optional
        Curved (equiangular) detector instead of flat. Default is False.

    Returns
    -------
    img : (nx, ny) ndarray
        Reconstruction [value] (float32).
    """
    sino = np.asarray(sino, dtype=float)
    ang_arr = np.asarray(ang_arr, dtype=float)
    _check_coverage(ang_arr, full=True)
    nu = sino.shape[1]
    x, y = _image_grid(img_shape, d_pix)
    img = np.zeros(img_shape)

    if curved:
        d_gamma = du/DSD
        gamma_arr = censpace(nu, d_gamma, su*d_gamma)
        q_arr = filter_sino(sino*DSO*np.cos(gamma_arr), d_gamma,
                            filter_type, cutoff, curved=True)
        for ang, q in zip(ang_arr, q_arr):
            p = -np.sin(ang)*x + np.cos(ang)*y
            dist = DSO - (np.cos(ang)*x + np.sin(ang)*y)
            gamma = np.arctan2(p, dist)
            img += np.interp(gamma, gamma_arr, q, left=0.0,
                             right=0.0)/(dist*dist + p*p)
    else:
        ds = du*DSO/DSD
        s_arr = censpace(nu, ds, su*ds)
        q_arr = filter_sino(sino*DSO/np.sqrt(DSO**2 + s_arr**2), ds,
                            filter_type, cutoff)
        for ang, q in zip(ang_arr, q_arr):
            p = -np.sin(ang)*x + np.cos(ang)*y
            U = (DSO - (np.cos(ang)*x + np.sin(ang)*y))/DSO
            img += np.interp(p/U, s_arr, q, left=0.0, right=0.0)/(U*U)
    return (np.pi/(2*ang_arr.size)*img).astype(np.float32)


def fdk_cone_3d(sino, ang_arr, img_shape, DSO, DSD, du=1.0, dv=1.0, su=0.0,
                sv=0.0, d_pix=1.0, filter_type="ramp", cutoff=0.5):
    """
    Return the FDK reconstruction of a circular cone-beam sinogram.

    Parameters
    ----------
    sino : (na, nu, nv) array_like
        Line integrals, flat panel.
    ang_arr : (na,) array_like
        Gantry angles [rad], evenly spaced over 2*pi.
    img_shape : (nx, ny, nz) tuple of int
        Volume shape.
    DSO, DSD : float
        Source-to-isocentre and source-to-detector distances [length].
    du, dv : float, optional
        Bin sizes [length]. Default is 1.
    su, sv : float, optional
        Detector shifts [bins]. Default is 0.
    d_pix : float, optional
        Voxel size [length]. Default is 1.
    filter_type, cutoff : optional
        As in fbp_par_2d; filtering is along u.

    Returns
    -------
    img : (nx, ny, nz) ndarray
        Reconstruction [value] (float32). Exact in the mid-plane;
        off the mid-plane FDK has its usual cone-beam errors.
    """
    sino = np.asarray(sino, dtype=float)
    ang_arr = np.asarray(ang_arr, dtype=float)
    _check_coverage(ang_arr, full=True)
    _, nu, nv = sino.shape
    ds = du*DSO/DSD
    dt = dv*DSO/DSD
    s0 = censpace(nu, ds, su*ds)[0]
    t0 = censpace(nv, dt, sv*dt)[0]
    s_arr = censpace(nu, ds, su*ds)[:, np.newaxis]
    t_arr = censpace(nv, dt, sv*dt)[np.newaxis, :]
    weight = DSO/np.sqrt(DSO**2 + s_arr**2 + t_arr**2)
    q_arr = filter_sino((sino*weight).transpose(0, 2, 1), ds, filter_type,
                        cutoff).transpose(0, 2, 1)

    x, y, z = _image_grid(img_shape, d_pix)
    img = np.zeros(img_shape)
    for ang, q in zip(ang_arr, q_arr):
        p = -np.sin(ang)*x + np.cos(ang)*y
        U = (DSO - (np.cos(ang)*x + np.sin(ang)*y))/DSO
        coords = np.stack([(p/U - s0)/ds, (z/U - t0)/dt])
        img += map_coordinates(q, coords, order=1, mode='constant',
                               cval=0.0)/(U*U)
    return (np.pi/(2*ang_arr.size)*img).astype(np.float32)
