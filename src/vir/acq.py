"""
Scan geometry: the image grid (Grid), the detector (Detector), the scan
trajectory (Scan), and the end points of a scan's rays for ray tracers and
analytic projections (ray_ends_circular, ray_ends_square).

Variables
---------
Stems and affixes follow the package variable library (nx, dx, x_arr,
x_bnd_arr, d_pix, nu, du, su, u_arr, u_bnd_arr, nu_lets, na, ang_arr, DSO,
DSD, z_arr, pitch, v_arr). Symbols used only here:

    x_c, y_c, z_c     float       centre of the grid on each axis [length]
    du_let, dv_let    float       detectorlet size [length]
    d_ang             float       angle between views [rad]
    ang0              float       first angle [rad]
    coverage          float       angular coverage [rad]
    n_rot             float       number of 2*pi rotations, coverage/(2*pi)
    na_rot            int, float  views per 2*pi rotation
    collimation       float       detector z extent at the isocentre
                                  [length]
    dz                float       source z travel between views [length]
    fan_angle         float       full fan angle [rad]
    z_int             (n_z,)      z of slices to interpolate [length]
    pt_src, pt_trg    (..., 3)    ray start and end points [length]
    kind              str         "par", "fan" or "cone"
    dist              float       distance from the centre to each side of
                                  a square detector ring [length]
    reach             float       ray length in units of dist (square)

Conventions
-----------
Detector shifts su and sv are in bins: a shift of su moves every bin by
su*du, as in vir.proj.

Helical travel per rotation is pitch*collimation, so z_arr is in the same
units as collimation. With collimation equal to the number of detector
rows and row spacing 1, z is in detector rows.

Circular scans use the vir.proj gantry: at angle ang the source sits at
DSO*(cos ang, sin ang, 0), the detector centre at -(DSD - DSO)*(cos ang,
sin ang, 0), and the detector u axis is (-sin ang, cos ang, 0). Parallel
rays run along (cos ang, sin ang, 0).
"""

import warnings

import numpy as np

from vir.core import as_vector, boundspace, censpace

# ----------------------------------------------------------------------------
# Image grid
# ----------------------------------------------------------------------------
_AXES = "xyz"


class Grid:
    """
    Regular 2-D or 3-D image grid centred on a point.

    Parameters
    ----------
    shape : int or tuple of int, optional
        Number of voxels per axis; an int gives ndim equal sizes. Default is
        512.
    d : float or array_like, optional
        Voxel size per axis [length]. Default is 1.0.
    c : float or array_like, optional
        Centre of the grid per axis [length]. Default is 0.0.
    ndim : int, optional
        Number of axes when shape is an int (2 or 3). Default is 3.

    Attributes
    ----------
    shape : tuple of int
        (nx, ny) or (nx, ny, nz).
    ndim : int
        2 or 3.
    nx, ny, nz : int
        Voxels per axis (nz only in 3-D).
    dx, dy, dz : float
        Voxel size per axis [length].
    d_pix : float or None
        Voxel size when all axes share it, otherwise None.
    x_c, y_c, z_c : float
        Grid centre per axis [length].
    x_arr, y_arr, z_arr : (n,) ndarray
        Voxel centres per axis [length].
    x_bnd_arr, y_bnd_arr, z_bnd_arr : (n + 1,) ndarray
        Voxel edges per axis [length].
    """

    def __init__(self, shape=512, d=1.0, c=0.0, ndim=3):
        if np.ndim(shape) > 0:
            ndim = len(shape)
        if ndim not in (2, 3):
            raise ValueError(f"shape: expected 2 or 3 axes, got {ndim}")

        n_vec = as_vector(shape, ndim, dtype=int)
        d_vec = as_vector(d, ndim)
        c_vec = as_vector(c, ndim)

        self.shape = tuple(int(n) for n in n_vec)
        self.ndim = ndim
        self.d_pix = float(d_vec[0]) if np.all(d_vec == d_vec[0]) else None

        for ax, n, d_ax, c_ax in zip(_AXES, n_vec, d_vec, c_vec):
            setattr(self, f"n{ax}", int(n))
            setattr(self, f"d{ax}", float(d_ax))
            setattr(self, f"{ax}_c", float(c_ax))
            setattr(self, f"{ax}_arr", censpace(n, d_ax, c_ax))
            setattr(self, f"{ax}_bnd_arr", boundspace(n, d_ax, c_ax))


# ----------------------------------------------------------------------------
# Detector
# ----------------------------------------------------------------------------
class Detector:
    """
    Line (1-D) or flat-panel (2-D) detector.

    Parameters
    ----------
    nu : int, optional
        Number of bins along u. Default is 512.
    du : float, optional
        Bin size along u [length]. Default is 1.0.
    su : float, optional
        Shift along u [bins]. Default is 0.0.
    nv : int, optional
        Number of bins along v. Default is None: a 1-D detector.
    dv : float, optional
        Bin size along v [length]. Default is du.
    sv : float, optional
        Shift along v [bins]. Default is 0.0.
    nu_lets, nv_lets : int, optional
        Detectorlets per bin along u and v. Default is 1.

    Attributes
    ----------
    ndim : int
        1 or 2.
    nu, du, su, nu_lets : int, float, float, int
        The u parameters.
    u_arr : (nu,) ndarray
        Bin centres along u [length].
    u_bnd_arr : (nu + 1,) ndarray
        Bin edges along u [length].
    du_let : float
        Detectorlet size along u [length].
    u_lets_arr : (nu, nu_lets) ndarray
        Detectorlet centres; row iu holds the detectorlets of bin iu.
    nv, dv, sv, nv_lets, v_arr, v_bnd_arr, dv_let, v_lets_arr
        The same along v; None for a 1-D detector.
    """

    def __init__(self, nu=512, du=1.0, su=0.0, nv=None, dv=None, sv=0.0,
                 nu_lets=1, nv_lets=1):
        self.ndim = 1 if nv is None else 2
        (self.nu, self.du, self.su, self.nu_lets, self.u_arr, self.u_bnd_arr,
         self.du_let, self.u_lets_arr) = _axis(nu, du, su, nu_lets)

        if nv is None:
            (self.nv, self.dv, self.sv, self.nv_lets, self.v_arr,
             self.v_bnd_arr, self.dv_let, self.v_lets_arr) = (None,)*8
        else:
            dv = du if dv is None else dv
            (self.nv, self.dv, self.sv, self.nv_lets, self.v_arr,
             self.v_bnd_arr, self.dv_let, self.v_lets_arr) = \
                _axis(nv, dv, sv, nv_lets)


def _axis(n, d, s, n_lets):
    """Sampling of one detector axis: counts, sizes, centres, edges, lets."""
    n, d, s, n_lets = int(n), float(d), float(s), int(n_lets)
    arr = censpace(n, d, s*d)
    bnd_arr = boundspace(n, d, s*d)
    d_let = d/n_lets
    lets_arr = censpace(n*n_lets, d_let, s*d).reshape(n, n_lets)
    return n, d, s, n_lets, arr, bnd_arr, d_let, lets_arr


# ----------------------------------------------------------------------------
# Scan trajectory
# ----------------------------------------------------------------------------
class Scan:
    """
    Gantry angles and source z positions of a circular or helical scan.

    Parameters
    ----------
    na : int, optional
        Number of views. Default is 512.
    coverage : float, optional
        Angular coverage [rad]; more than 2*pi for helical scans. Default is
        2*pi.
    ang0 : float, optional
        First angle [rad]. Default is 0.0.
    endpoint : bool, optional
        If True, ang0 + coverage is the last angle. Default is False.
    DSO, DSD : float, optional
        Source-to-isocentre and source-to-detector distances [length].
        Required for fan beam. Default is np.inf (parallel beam).
    fan_angle : float, optional
        Full fan angle [rad]; nonzero selects fan beam. Default is 0.0.
    pitch : float, optional
        Table travel per rotation over the collimation. Default is 0.0
        (circular scan).
    collimation : float, optional
        Detector z extent at the isocentre [length]. Default is 1.0.

    Attributes
    ----------
    na, coverage, ang0, endpoint, DSO, DSD, fan_angle, pitch, collimation
        The parameters.
    ang_arr : (na,) ndarray
        Gantry angles [rad].
    d_ang : float
        Angle between views [rad].
    n_rot : float
        Number of rotations, coverage/(2*pi).
    na_rot : int or float
        Views per rotation (a float, with a warning, when d_ang does not
        divide 2*pi).
    kind : str
        "fan" or "par".
    fov : float or None
        Fan-beam field of view, 2*DSO*sin(fan_angle/2) [length]; None for
        parallel beam.
    dz : float
        Source z travel between views [length].
    z_arr : (na,) ndarray
        Source z at each view, centred on 0 [length].

    Raises
    ------
    ValueError
        If fan_angle is set without finite DSO and DSD.
    """

    def __init__(self, na=512, coverage=2.0*np.pi, ang0=0.0, endpoint=False,
                 DSO=np.inf, DSD=np.inf, fan_angle=0.0, pitch=0.0,
                 collimation=1.0):
        self.na = int(na)
        self.coverage = float(coverage)
        self.ang0 = float(ang0)
        self.endpoint = endpoint
        self.DSO = DSO
        self.DSD = DSD
        self.fan_angle = float(fan_angle)
        self.pitch = float(pitch)
        self.collimation = float(collimation)

        self.ang_arr, self.d_ang = np.linspace(
            self.ang0, self.ang0 + self.coverage, self.na,
            endpoint=self.endpoint, retstep=True)
        self.n_rot = self.coverage/(2.0*np.pi)
        self._set_na_rot()

        if self.fan_angle != 0.0:
            if not (np.isfinite(DSO) and np.isfinite(DSD)):
                raise ValueError("DSO, DSD: required (finite) for fan beam")
            self.kind = "fan"
            self.fov = 2.0*self.DSO*np.sin(self.fan_angle/2.0)
        else:
            self.kind = "par"
            self.fov = None

        self._set_z()

    def _set_na_rot(self):
        """Set na_rot = 2*pi/d_ang; warn if it is not a whole number."""
        na_rot = 2.0*np.pi/self.d_ang
        if np.isclose(na_rot, round(na_rot)):
            self.na_rot = round(na_rot)
        else:
            self.na_rot = na_rot
            warnings.warn("d_ang does not evenly divide 2*pi", stacklevel=3)

    def _set_z(self, z_arr=None):
        """Set dz and z_arr from the pitch (or use the given z_arr)."""
        self.dz = self.pitch*self.collimation*self.n_rot/self.na
        if z_arr is None:
            self.z_arr = censpace(self.na, self.dz)
        else:
            self.z_arr = np.asarray(z_arr, dtype=float)

    def update_angles(self, ang_arr, d_ang=None, coverage=None, z_arr=None):
        """
        Replace the gantry angles with a custom array.

        Parameters
        ----------
        ang_arr : array_like
            Gantry angles [rad].
        d_ang : float, optional
            Angle between views [rad]. Default is the mean spacing of
            ang_arr.
        coverage : float, optional
            Angular coverage [rad]. Default is
            ang_arr[-1] - ang_arr[0] + d_ang.
        z_arr : array_like, optional
            Source z at each view [length]. Default is recomputed from the
            pitch for the new angles.
        """
        self.ang_arr = np.asarray(ang_arr, dtype=float)
        self.na = self.ang_arr.size
        self.ang0 = float(self.ang_arr[0])

        if d_ang is None:
            self.d_ang = float(np.mean(np.diff(self.ang_arr)))
        else:
            self.d_ang = float(d_ang)
        if coverage is None:
            self.coverage = float(self.ang_arr[-1] - self.ang_arr[0]
                                  + self.d_ang)
        else:
            self.coverage = float(coverage)

        self.n_rot = self.coverage/(2.0*np.pi)
        self._set_na_rot()
        self._set_z(z_arr)

    def interp_z(self, z_int, ang, v_arr, all_views=False):
        """
        Return the acquired views and detector rows nearest to slice(s) of
        interest at a gantry angle, for helical interpolation.

        Parameters
        ----------
        z_int : float or array_like
            z of the slices of interest [length].
        ang : float
            Gantry angle [rad]; taken modulo 2*pi.
        v_arr : (nv,) array_like
            Detector row positions relative to the source z, ascending
            [length].
        all_views : bool, optional
            If True, return the values for every rotation at this angle;
            otherwise only the closest rotation. Default is False.

        Returns
        -------
        ia_next, dang_next : ndarray
            Indices of the views at or just after ang (one per rotation),
            and their angular distance from it [rad].
        iv_next, dz_next : ndarray, last axis (below, above)
            Indices of the rows just below and above each slice at those
            views, and their z distance from it [length].
        ia_prev, dang_prev, iv_prev, dz_prev : ndarray
            The same for the views at or just before ang.

        Notes
        -----
        With all_views=True the arrays run over rotations (first axis) and
        slices. Otherwise the closest rotation is chosen separately for the
        row below and the row above each slice (by row distance plus view
        distance in units of d_ang), so the last axis is (below, above).
        """
        z_int = np.array(z_int)
        v_arr = np.asarray(v_arr, dtype=float)
        nv = v_arr.size
        n_z = z_int.size
        iz = range(n_z)

        # This angle in every rotation
        ang = ang % (2.0*np.pi)
        angs = np.arange(np.ceil(self.n_rot) + 1)*2.0*np.pi + ang

        # Views at or just after each angle
        ia_next = np.searchsorted(self.ang_arr, angs, side='left')
        ia_next = np.where(np.isclose(self.ang_arr[ia_next - 1], angs),
                           ia_next - 1, ia_next)
        ia_next = ia_next % self.na

        # Views at or just before each angle
        ia_prev = np.where(np.isclose(self.ang_arr[ia_next], angs),
                           ia_next, ia_next - 1)
        ia_prev = ia_prev % self.na

        # Drop a duplicate final pair
        if ia_prev[-1] == ia_prev[-2] and ia_next[-1] == ia_next[-2]:
            ia_prev = ia_prev[:-1]
            ia_next = ia_next[:-1]
            angs = angs[:-1]

        # Row z positions at each of those views
        z_rows_next = np.add.outer(self.z_arr[ia_next], v_arr)
        z_rows_prev = np.add.outer(self.z_arr[ia_prev], v_arr)

        # Angular distances of the views from the angle
        dang_prev = np.tile(self.ang_arr[ia_prev] - angs, [n_z, 1]).T
        dang_next = np.tile(self.ang_arr[ia_next] - angs, [n_z, 1]).T
        dang_next = dang_next % (2*np.pi)
        for dang in (dang_prev, dang_next):
            dang[np.isclose(dang, 0.0) | np.isclose(dang, 2*np.pi)] = 0.0

        # Rows just below (lo) and above (hi) each slice, and their distances
        iv_lo_next, iv_hi_next, dz_lo_next, dz_hi_next = \
            _rows_around(z_rows_next, z_int, nv)
        iv_lo_prev, iv_hi_prev, dz_lo_prev, dz_hi_prev = \
            _rows_around(z_rows_prev, z_int, nv)

        if all_views:
            return (ia_next, dang_next,
                    np.stack([iv_lo_next, iv_hi_next], axis=-1),
                    np.stack([dz_lo_next, dz_hi_next], axis=-1),
                    ia_prev, dang_prev,
                    np.stack([iv_lo_prev, iv_hi_prev], axis=-1),
                    np.stack([dz_lo_prev, dz_hi_prev], axis=-1))

        # Rows on the wrong side of the slice are excluded
        dz_lo_next = np.where(dz_lo_next <= 0, dz_lo_next, -np.inf)
        dz_hi_next = np.where(dz_hi_next >= 0, dz_hi_next, np.inf)
        dz_lo_prev = np.where(dz_lo_prev <= 0, dz_lo_prev, -np.inf)
        dz_hi_prev = np.where(dz_hi_prev >= 0, dz_hi_prev, np.inf)

        # Closest rotation: row distance and view distance (in d_ang) combined
        i_lo = np.hypot(dz_lo_next, dang_next/self.d_ang).argmin(axis=0)
        i_hi = np.hypot(dz_hi_next, dang_next/self.d_ang).argmin(axis=0)
        ia_next_out = np.stack([ia_next[i_lo], ia_next[i_hi]], axis=-1)
        dang_next_out = np.stack([dang_next[i_lo, iz], dang_next[i_hi, iz]],
                                 axis=-1)
        iv_next = np.stack([iv_lo_next[i_lo, iz], iv_hi_next[i_hi, iz]],
                           axis=-1)
        dz_next = np.stack([dz_lo_next[i_lo, iz], dz_hi_next[i_hi, iz]],
                           axis=-1)

        i_lo = np.hypot(dz_lo_prev, dang_prev/self.d_ang).argmin(axis=0)
        i_hi = np.hypot(dz_hi_prev, dang_prev/self.d_ang).argmin(axis=0)
        ia_prev_out = np.stack([ia_prev[i_lo], ia_prev[i_hi]], axis=-1)
        dang_prev_out = np.stack([dang_prev[i_lo, iz], dang_prev[i_hi, iz]],
                                 axis=-1)
        iv_prev = np.stack([iv_lo_prev[i_lo, iz], iv_hi_prev[i_hi, iz]],
                           axis=-1)
        dz_prev = np.stack([dz_lo_prev[i_lo, iz], dz_hi_prev[i_hi, iz]],
                           axis=-1)

        return (ia_next_out, dang_next_out, iv_next, dz_next,
                ia_prev_out, dang_prev_out, iv_prev, dz_prev)

    def u_arr(self, nu):
        """
        Return fan-beam detector bin centres.

        Parameters
        ----------
        nu : int
            Number of bins.

        Returns
        -------
        u_arr : (nu,) ndarray
            Centres spaced fan_angle/nu*DSD apart (arc length at the
            detector), centred on 0 [length].
        """
        return censpace(nu, self.fan_angle/nu*self.DSD)

    def gamma_arr(self, n_gamma):
        """
        Return fan angle centres.

        Parameters
        ----------
        n_gamma : int
            Number of fan angles.

        Returns
        -------
        gamma_arr : (n_gamma,) ndarray
            Angles spaced fan_angle/n_gamma apart, centred on 0 [rad].
        """
        return censpace(n_gamma, self.fan_angle/n_gamma)


def _rows_around(z_rows, z_int, nv):
    """
    For each view (row of z_rows) and slice, the indices of the rows just
    below and above the slice (equal counts as below), clipped to the
    detector, and their z distances from the slice.
    """
    n_view = z_rows.shape[0]
    iv_lo = np.zeros((n_view, z_int.size), dtype=int)
    iv_hi = np.zeros((n_view, z_int.size), dtype=int)
    for i in range(n_view):
        iv = np.array(np.searchsorted(z_rows[i, :], z_int))
        hit = np.isclose(z_rows[i, iv.clip(0, nv - 1)], z_int)
        iv_hi[i, :] = iv.clip(0, nv - 1)
        iv_lo[i, :] = np.where(hit, iv, iv - 1).clip(0, nv - 1)

    rows = np.arange(n_view)[:, np.newaxis]
    dz_lo = z_rows[rows, iv_lo] - z_int
    dz_hi = z_rows[rows, iv_hi] - z_int
    return iv_lo, iv_hi, dz_lo, dz_hi


# ----------------------------------------------------------------------------
# Ray end points
# ----------------------------------------------------------------------------
def ray_ends_circular(u_arr, ang_arr, kind="par", DSO=None, DSD=None,
                      v_arr=None):
    """
    Return the end points of every ray of a circular parallel, fan or cone
    beam scan.

    Parameters
    ----------
    u_arr : (nu,) or (nu, nu_lets) array_like
        Detector positions along u [length]. A 2-D array (detectorlets) is
        allowed only without v_arr.
    ang_arr : (na,) or (na, na_lets) array_like
        Gantry angles [rad].
    kind : {"par", "fan", "cone"}, optional
        Beam geometry. Default is "par".
    DSO, DSD : float, optional
        Source-to-isocentre and source-to-detector distances [length].
        Required for "fan" and "cone"; for "par" both ends default to 100
        times the largest |u| from the centre.
    v_arr : (nv,) array_like, optional
        Detector positions along z [length]. Required for "cone"; for "par"
        and "fan" it stacks one 2-D scan per z.

    Returns
    -------
    pt_src, pt_trg : ndarray
        Ray start and end points [length], shape
        ang_arr.shape + u_arr.shape + (3,), or with v_arr
        ang_arr.shape + (nv, nu, 3), the sinogram order.

    Raises
    ------
    ValueError
        For an unknown kind, missing DSO, DSD or v_arr, or a 2-D u_arr
        with v_arr.
    """
    u_arr = np.asarray(u_arr, dtype=float)
    ang_arr = np.asarray(ang_arr, dtype=float)
    if v_arr is not None:
        v_arr = np.asarray(v_arr, dtype=float)
        if u_arr.ndim != 1 or v_arr.ndim != 1:
            raise ValueError("u_arr and v_arr: expected 1-D arrays when "
                             "v_arr is given")
        u = u_arr[np.newaxis, :]
        v = v_arr[:, np.newaxis]
    else:
        u = u_arr
        v = None

    if kind in ("fan", "cone"):
        if DSO is None or DSD is None:
            raise ValueError(f"DSO, DSD: required for kind={kind!r}")
        if kind == "cone" and v_arr is None:
            raise ValueError("v_arr: required for kind='cone'")
        # Source on +x and detector on -x before rotation (vir.proj gantry)
        x_src, x_trg = DSO, -(DSD - DSO)
        u_src, u_trg = 0.0, u
        z_trg = 0.0 if v is None else v
        z_src = 0.0 if (kind == "cone" or v is None) else v
    elif kind == "par":
        reach = 100.0*np.max(np.abs(u_arr))
        x_src = -reach if DSO is None else -DSO
        x_trg = reach if DSD is None else DSD - (DSO or 0.0)
        u_src = u_trg = u
        z_src = z_trg = 0.0 if v is None else v
    else:
        raise ValueError(f"kind: expected 'par', 'fan' or 'cone', got "
                         f"{kind!r}")

    det_shape = u_arr.shape if v is None else v_arr.shape + u_arr.shape
    shape = ang_arr.shape + det_shape

    # Rotate the local (x, u) frame by each angle, broadcast over the bins
    cos_ang = np.cos(ang_arr).reshape(ang_arr.shape + (1,)*len(det_shape))
    sin_ang = np.sin(ang_arr).reshape(ang_arr.shape + (1,)*len(det_shape))

    def place(x, u_loc, z):
        """World points of local (x, u, z) positions at each angle."""
        x = np.broadcast_to(x, shape)
        u_loc = np.broadcast_to(u_loc, shape)
        return np.stack([x*cos_ang - u_loc*sin_ang,
                         x*sin_ang + u_loc*cos_ang,
                         np.broadcast_to(z, shape)], axis=-1)

    return place(x_src, u_src, z_src), place(x_trg, u_trg, z_trg)


def ray_ends_square(u_arr, dist, ang_arr, reach=5.0):
    """
    Return the end points of the rays of a square ring of four detector
    arrays, each ray leaving its detector at a set angle.

    Parameters
    ----------
    u_arr : (nu,) array_like
        Detector positions along each side [length].
    dist : float
        Distance from the centre to each side [length].
    ang_arr : (na,) array_like
        Angle of each line of response from its side's x axis [rad].
    reach : float, optional
        Ray length in units of dist, long enough to cross the field of
        view. Default is 5.0.

    Returns
    -------
    pt_src, pt_trg : (nu, na, 4, 3) ndarray
        Ray start (on the detector) and end points [length] for sides
        0 to 3.

    Notes
    -----
    Side 0 lies at y = -dist with detectors at x = u. Side 1 is side 0
    reflected about y = x, and sides 2 and 3 are sides 0 and 1 reflected
    through the centre; each ray direction is reflected with its side.
    """
    u_arr = np.asarray(u_arr, dtype=float)
    ang_arr = np.asarray(ang_arr, dtype=float)
    nu, na = u_arr.size, ang_arr.size
    u = np.broadcast_to(u_arr[:, np.newaxis], (nu, na))
    zero = np.zeros((nu, na))

    # Side 0 start points and directions; the others by reflection
    x0, y0 = u, np.full((nu, na), -dist)
    cos_ang = np.broadcast_to(np.cos(ang_arr), (nu, na))
    sin_ang = np.broadcast_to(np.sin(ang_arr), (nu, na))
    pt_src = np.stack([np.stack([x0, y0, zero], axis=-1),
                       np.stack([y0, x0, zero], axis=-1),
                       np.stack([-x0, -y0, zero], axis=-1),
                       np.stack([-y0, -x0, zero], axis=-1)], axis=-2)
    dir_vec = np.stack([np.stack([cos_ang, sin_ang, zero], axis=-1),
                        np.stack([sin_ang, cos_ang, zero], axis=-1),
                        np.stack([-cos_ang, -sin_ang, zero], axis=-1),
                        np.stack([-sin_ang, -cos_ang, zero], axis=-1)],
                       axis=-2)
    return pt_src, pt_src + reach*dist*dir_vec
