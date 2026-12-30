"""
Exact sinograms of simple shapes, for checking the projectors and making
test data: circles and ellipses (2-D), spheres and convex polyhedra (3-D),
as line integrals, bin-averaged line integrals or frustum volumes. The
matching voxelised shapes are in vir.phantoms.

Variables
---------
Stems and affixes follow the package variable library (ang_arr, u_arr,
v_arr, du, dv, DSO, DSD, rho, pt, u_hat, v_hat, P, S). Symbols used only
here:

    C                 (3,)        circle [x0, y0, r] in the image plane
    E                 (5,)        ellipse [x0, y0, a, b, theta]: semi-axis
                                  a along angle theta [rad], b across it
    S                 (4,)        sphere [x0, y0, z0, r]
    P                 (n_pl, 4)   convex polyhedron as planes [n, d] with
                                  the inside n.x <= d (analytic_geom form)
    pt_src, pt_trg    (..., 3)    two points on each ray [length]; rays
                                  are treated as infinite lines
    det_c             (3,)        detector centre [length]
    n_sub             int         Gauss-Legendre nodes per bin and axis
                                  (1 = value at the bin centre)
    n_quad            int         Gauss-Legendre nodes per axis
    nsrc_lets         int         sourcelets across a source (line
                                  geometry); rays start at their centres
    p_lets, z_lets    (nsrc, n_lets)  sourcelet positions [length]
    dirs, weights     (n_q, 3), (n_q,)  quadrature directions and weights
                                  on the unit sphere (e.g. Lebedev)

Conventions
-----------
Geometry is that of vir.proj.pf: source at DSO*(cos, sin, 0), detector
centre at -(DSD - DSO)*(cos, sin, 0), u_hat = (-sin, cos, 0), v_hat = z;
parallel rays along (cos, sin, 0) through u*u_hat + v*v_hat. The line
geometry is that of vir.proj.dd.dd_fp_line: sources at (DSO, p, z),
detector point (u, v) at (DSO - DSD, p + u, z + v), sinogram (nsrc_p,
nsrc_z, nv, nu).

Line integral: rho times chord length, sampled at the bin centre, or
averaged over the bin with n_sub > 1 (what pd and dd compute; rd samples
centres). Frustum volume: the volume of the object inside each pixel's
frustum, a different quantity (it sums to the object volume over the
detector) that matches the projectors only in the parallel limit
(volume = mean line integral*du*dv).
"""

from itertools import combinations

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from vir.analytic_geom import (line_from_points, line_polyhedron_inter,
                               plane_from_points)
from vir.proj.pf import HAVE_NUMBA, njit, prange

EPS = 1e-9


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def _gauss(n):
    """Return Gauss-Legendre nodes on [-1/2, 1/2] and weights summing to 1."""
    g, w = np.polynomial.legendre.leggauss(n)
    return 0.5*g, 0.5*w


def _sub_bins(arr, d, n_sub):
    """Return (n, n_sub) Gauss nodes across each bin centred at arr, and
    their weights; d defaults to the spacing of arr."""
    arr = np.asarray(arr, dtype=float).ravel()
    if n_sub <= 1 or (d is None and arr.size < 2):
        return arr[:, np.newaxis], np.ones(1)
    if d is None:
        d = arr[1] - arr[0]
    g, w = _gauss(n_sub)
    return arr[:, np.newaxis] + d*g, w


def _circular_ends(ang_arr, u_sub, v_sub, DSO, DSD):
    """Return source and detector points (na, nv, nu, kv, ku, 3)."""
    c = np.cos(ang_arr)[:, None, None, None, None]
    s = np.sin(ang_arr)[:, None, None, None, None]
    u = u_sub[None, None, :, None, :]
    v = v_sub[None, :, None, :, None]
    pt_src = np.stack(np.broadcast_arrays(DSO*c, DSO*s, 0*c), -1)
    pt_trg = np.stack(np.broadcast_arrays(-(DSD - DSO)*c - u*s,
                                          -(DSD - DSO)*s + u*c, v + 0*c), -1)
    return pt_src, pt_trg


def _parallel_ends(ang_arr, u_sub, v_sub):
    """Return two points on each parallel ray (na, nv, nu, kv, ku, 3)."""
    c = np.cos(ang_arr)[:, None, None, None, None]
    s = np.sin(ang_arr)[:, None, None, None, None]
    u = u_sub[None, None, :, None, :]
    v = v_sub[None, :, None, :, None]
    pt_src = np.stack(np.broadcast_arrays(-u*s, u*c, v + 0*c), -1)
    r_hat = np.stack(np.broadcast_arrays(c, s, 0*c), -1)
    return pt_src, pt_src + r_hat


def _bin_mean(L, wu, wv):
    """Average (..., kv, ku) Gauss samples over the last two axes."""
    return np.einsum('...lk,k,l->...', L, wu, wv)


# ----------------------------------------------------------------------------
# Chords through shapes
# ----------------------------------------------------------------------------
def sphere_chords(S, pt_src, pt_trg, rho=1.0):
    """
    Return rho times the chord of each line through a sphere.

    Parameters
    ----------
    S : (4,) array_like
        Sphere [x0, y0, z0, r] [length].
    pt_src, pt_trg : (..., 3) array_like
        Two points on each line [length]; they broadcast.
    rho : float, optional
        Value inside the sphere. Default is 1.

    Returns
    -------
    L : (...) ndarray
        Line integrals [value*length].
    """
    pt_c = np.asarray(S[:3], dtype=float)
    r = S[3]
    pt_src = np.asarray(pt_src, dtype=float)
    r_vec = np.asarray(pt_trg, dtype=float) - pt_src
    r_hat = r_vec/np.linalg.norm(r_vec, axis=-1, keepdims=True)
    w = pt_c - pt_src
    t = np.sum(w*r_hat, axis=-1)
    d2 = np.sum(w*w, axis=-1) - t*t
    return 2.0*rho*np.sqrt(np.clip(r*r - d2, 0, None))


def polyhedron_chords(P, pt_src, pt_trg, rho=1.0):
    """
    Return rho times the chord of each line through a convex polyhedron.

    Parameters
    ----------
    P : (n_pl, 4) array_like
        Planes [n, d] with the inside n.x <= d.
    pt_src, pt_trg : (..., 3) array_like
        Two points on each line [length]; they broadcast.
    rho : float, optional
        Value inside the polyhedron. Default is 1.

    Returns
    -------
    L : (...) ndarray
        Line integrals [value*length].
    """
    L = line_from_points(pt_src, pt_trg)
    t_entry, t_exit = line_polyhedron_inter(L, P, EPS)
    r_len = np.linalg.norm(L[..., 1, :], axis=-1)
    L = np.where(t_exit > t_entry, (t_exit - t_entry)*r_len, 0.0)
    return rho*np.nan_to_num(L, nan=0.0, posinf=0.0)


def box_planes(pt_c, size):
    """
    Return the planes of an axis-aligned box.

    Parameters
    ----------
    pt_c : (3,) array_like
        Box centre [length].
    size : (3,) array_like
        Side lengths [length].

    Returns
    -------
    P : (6, 4) ndarray
        Planes [n, d] with the inside n.x <= d.
    """
    pt_c = np.asarray(pt_c, dtype=float)
    half = np.asarray(size, dtype=float)/2
    lo, hi = pt_c - half, pt_c + half
    return np.array([[1., 0., 0., hi[0]], [-1., 0., 0., -lo[0]],
                     [0., 1., 0., hi[1]], [0., -1., 0., -lo[1]],
                     [0., 0., 1., hi[2]], [0., 0., -1., -lo[2]]])


def polyhedron_vertices(P):
    """
    Return the vertices of a convex polyhedron.

    Parameters
    ----------
    P : (n_pl, 4) array_like
        Planes [n, d] with the inside n.x <= d.

    Returns
    -------
    V : (n_v, 3) ndarray
        Unique vertices (rounded to 1e-8), empty if the polyhedron is.
    """
    P = np.asarray(P, dtype=float)
    verts = []
    for idx in combinations(range(len(P)), 3):
        A = P[list(idx), :3]
        if abs(np.linalg.det(A)) < EPS:
            continue
        pt = np.linalg.solve(A, P[list(idx), 3])
        if np.all(P[:, :3] @ pt <= P[:, 3] + EPS):
            verts.append(pt)
    if not verts:
        return np.empty((0, 3))
    return np.unique(np.round(np.asarray(verts), 8), axis=0)


# ----------------------------------------------------------------------------
# 2-D sinograms
# ----------------------------------------------------------------------------
def circle_sino_par_2d(C, ang_arr, u_arr, du=None, n_sub=1, rho=1.0):
    """
    Return the parallel-beam sinogram of a circle.

    Parameters
    ----------
    C : (3,) array_like
        Circle [x0, y0, r] [length].
    ang_arr : (na,) array_like
        Gantry angles [rad].
    u_arr : (nu,) array_like
        Bin centres [length].
    du : float, optional
        Bin size for n_sub > 1 [length]. Default is the spacing of u_arr.
    n_sub : int, optional
        Gauss nodes per bin; 1 (default) samples the centre.
    rho : float, optional
        Value inside the circle. Default is 1.

    Returns
    -------
    sino : ang_arr.shape + u_arr.shape ndarray
        Line integrals [value*length].
    """
    x0, y0, r = C
    ang_arr = np.asarray(ang_arr, dtype=float)
    u_arr = np.asarray(u_arr, dtype=float)
    u_sub, w = _sub_bins(u_arr, du, n_sub)
    # The centre projects to u_c; ray u passes at distance u - u_c
    u_c = (-np.sin(ang_arr)*x0 + np.cos(ang_arr)*y0)[..., None, None]
    t = u_sub - u_c
    sino = 2.0*rho*np.sqrt(np.clip(r*r - t*t, 0, None)) @ w
    return sino.reshape(ang_arr.shape + u_arr.shape)


def circle_sino_fan_2d(C, ang_arr, u_arr, DSO, DSD, du=None, n_sub=1,
                       rho=1.0):
    """
    Return the flat-detector fan-beam sinogram of a circle.

    Parameters
    ----------
    C : (3,) array_like
        Circle [x0, y0, r] [length].
    ang_arr : (na,) array_like
        Gantry angles [rad].
    u_arr : (nu,) array_like
        Bin centres on the detector [length].
    DSO, DSD : float
        Source-to-isocentre and source-to-detector distances [length].
    du, n_sub, rho : optional
        As in circle_sino_par_2d.

    Returns
    -------
    sino : ang_arr.shape + u_arr.shape ndarray
        Line integrals [value*length].

    Notes
    -----
    Ray u leaves the source at angle ang + pi - gamma, gamma =
    atan(u/DSD); its signed distance from (x0, y0) is
    x0*sin(ang - gamma) - y0*cos(ang - gamma) + DSO*sin(gamma).
    """
    x0, y0, r = C
    ang_arr = np.asarray(ang_arr, dtype=float)
    u_arr = np.asarray(u_arr, dtype=float)
    u_sub, w = _sub_bins(u_arr, du, n_sub)
    gamma = np.arctan(u_sub/DSD)
    phi = ang_arr[..., None, None] - gamma
    t = x0*np.sin(phi) - y0*np.cos(phi) + DSO*np.sin(gamma)
    sino = 2.0*rho*np.sqrt(np.clip(r*r - t*t, 0, None)) @ w
    return sino.reshape(ang_arr.shape + u_arr.shape)


def ellipse_sino_par_2d(E, ang_arr, u_arr, du=None, n_sub=1, rho=1.0):
    """
    Return the parallel-beam sinogram of an ellipse.

    Parameters
    ----------
    E : (5,) array_like
        Ellipse [x0, y0, a, b, theta]: centre [length], semi-axis a along
        angle theta [rad] and b across it [length].
    ang_arr : (na,) array_like
        Gantry angles [rad].
    u_arr : (nu,) array_like
        Bin centres [length].
    du, n_sub, rho : optional
        As in circle_sino_par_2d.

    Returns
    -------
    sino : ang_arr.shape + u_arr.shape ndarray
        Line integrals [value*length].

    Notes
    -----
    A line at distance t from the centre, with unit normal at angle phi to
    the a axis, cuts a chord 2*a*b*sqrt(f - t^2)/f, f = a^2 cos^2(phi) +
    b^2 sin^2(phi). Here the normal is u_hat, so phi = ang + pi/2 - theta.
    """
    x0, y0, a, b, theta = E
    ang_arr = np.asarray(ang_arr, dtype=float)
    u_arr = np.asarray(u_arr, dtype=float)
    u_sub, w = _sub_bins(u_arr, du, n_sub)
    u_c = (-np.sin(ang_arr)*x0 + np.cos(ang_arr)*y0)[..., None, None]
    t = u_sub - u_c
    f = (a*a*np.sin(ang_arr - theta)**2
         + b*b*np.cos(ang_arr - theta)**2)[..., None, None]
    sino = (2.0*rho*a*b/f*np.sqrt(np.clip(f - t*t, 0, None))) @ w
    return sino.reshape(ang_arr.shape + u_arr.shape)


# ----------------------------------------------------------------------------
# 3-D sinograms: circular parallel and cone beam
# ----------------------------------------------------------------------------
def sphere_sino_par_3d(S, ang_arr, u_arr, v_arr, du=None, dv=None, n_sub=1,
                       rho=1.0):
    """
    Return the parallel-beam sinogram of a sphere.

    Parameters
    ----------
    S : (4,) array_like
        Sphere [x0, y0, z0, r] [length].
    ang_arr : (na,) array_like
        Gantry angles [rad].
    u_arr, v_arr : (nu,), (nv,) array_like
        Bin centres [length].
    du, dv : float, optional
        Bin sizes for n_sub > 1 [length]. Default is the spacing of u_arr
        and v_arr.
    n_sub : int, optional
        Gauss nodes per bin and axis; 1 (default) samples the centre.
    rho : float, optional
        Value inside the sphere. Default is 1.

    Returns
    -------
    sino : (na, nv, nu) ndarray
        Line integrals [value*length].
    """
    ang_arr = np.atleast_1d(np.asarray(ang_arr, dtype=float))
    u_sub, wu = _sub_bins(u_arr, du, n_sub)
    v_sub, wv = _sub_bins(np.atleast_1d(v_arr), dv, n_sub)
    pt_src, pt_trg = _parallel_ends(ang_arr, u_sub, v_sub)
    return _bin_mean(sphere_chords(S, pt_src, pt_trg, rho), wu, wv)


def sphere_sino_cone_3d(S, ang_arr, u_arr, v_arr, DSO, DSD, du=None,
                        dv=None, n_sub=1, rho=1.0):
    """
    Return the flat-panel cone-beam sinogram of a sphere.

    Parameters
    ----------
    S : (4,) array_like
        Sphere [x0, y0, z0, r] [length].
    ang_arr : (na,) array_like
        Gantry angles [rad].
    u_arr, v_arr : (nu,), (nv,) array_like
        Bin centres on the detector [length].
    DSO, DSD : float
        Source-to-isocentre and source-to-detector distances [length].
    du, dv, n_sub, rho : optional
        As in sphere_sino_par_3d.

    Returns
    -------
    sino : (na, nv, nu) ndarray
        Line integrals [value*length], exact 3-D point-to-line distance.
    """
    ang_arr = np.atleast_1d(np.asarray(ang_arr, dtype=float))
    u_sub, wu = _sub_bins(u_arr, du, n_sub)
    v_sub, wv = _sub_bins(np.atleast_1d(v_arr), dv, n_sub)
    pt_src, pt_trg = _circular_ends(ang_arr, u_sub, v_sub, DSO, DSD)
    return _bin_mean(sphere_chords(S, pt_src, pt_trg, rho), wu, wv)


def polyhedron_sino_par_3d(P, ang_arr, u_arr, v_arr=(0.0,), du=None,
                           dv=None, n_sub=1, rho=1.0):
    """
    Return the parallel-beam sinogram of a convex polyhedron.

    Parameters
    ----------
    P : (n_pl, 4) array_like
        Planes [n, d] with the inside n.x <= d.
    ang_arr : (na,) array_like
        Gantry angles [rad].
    u_arr : (nu,) array_like
        Bin centres [length].
    v_arr : (nv,) array_like, optional
        Bin centres in z [length]. Default is (0,).
    du, dv, n_sub, rho : optional
        As in sphere_sino_par_3d.

    Returns
    -------
    sino : (na, nv, nu) ndarray
        Line integrals [value*length].
    """
    ang_arr = np.atleast_1d(np.asarray(ang_arr, dtype=float))
    u_sub, wu = _sub_bins(u_arr, du, n_sub)
    v_sub, wv = _sub_bins(np.atleast_1d(v_arr), dv, n_sub)
    pt_src, pt_trg = _parallel_ends(ang_arr, u_sub, v_sub)
    return _bin_mean(polyhedron_chords(P, pt_src, pt_trg, rho), wu, wv)


def polyhedron_sino_cone_3d(P, ang_arr, u_arr, v_arr, DSO, DSD, du=None,
                            dv=None, n_sub=1, rho=1.0):
    """
    Return the flat-panel cone-beam sinogram of a convex polyhedron.

    Parameters
    ----------
    P : (n_pl, 4) array_like
        Planes [n, d] with the inside n.x <= d.
    ang_arr : (na,) array_like
        Gantry angles [rad].
    u_arr, v_arr : (nu,), (nv,) array_like
        Bin centres on the detector [length].
    DSO, DSD : float
        Source-to-isocentre and source-to-detector distances [length].
    du, dv, n_sub, rho : optional
        As in sphere_sino_par_3d.

    Returns
    -------
    sino : (na, nv, nu) ndarray
        Line integrals [value*length].
    """
    ang_arr = np.atleast_1d(np.asarray(ang_arr, dtype=float))
    u_sub, wu = _sub_bins(u_arr, du, n_sub)
    v_sub, wv = _sub_bins(np.atleast_1d(v_arr), dv, n_sub)
    pt_src, pt_trg = _circular_ends(ang_arr, u_sub, v_sub, DSO, DSD)
    return _bin_mean(polyhedron_chords(P, pt_src, pt_trg, rho), wu, wv)


# ----------------------------------------------------------------------------
# 3-D sinograms: line geometry, (nsrc_p, nsrc_z, nv, nu)
# ----------------------------------------------------------------------------
def _line_setup(nu, nv, src_p_arr, src_z_arr, du, dv, su, sv, n_sub,
                nsrc_lets, wsrc_p, wsrc_z, src_lets_mask_p, src_lets_mask_z):
    """Return sourcelet positions (nsrc, n_lets), Gauss sub-bins with
    weights, and the masks (nsrc_p, nu, n_lets), (nsrc_z, nv, n_lets)."""
    src_p_arr = np.atleast_1d(np.asarray(src_p_arr, dtype=float))
    src_z_arr = np.atleast_1d(np.asarray(src_z_arr, dtype=float))
    lets = np.arange(nsrc_lets) - (nsrc_lets - 1)/2.0
    p_lets = src_p_arr[:, None] + lets[None, :]*wsrc_p/nsrc_lets
    z_lets = src_z_arr[:, None] + lets[None, :]*wsrc_z/nsrc_lets
    u_sub, wu = _sub_bins(du*(np.arange(nu) - (nu - 1)/2.0 + su), du, n_sub)
    v_sub, wv = _sub_bins(dv*(np.arange(nv) - (nv - 1)/2.0 + sv), dv, n_sub)
    masks = []
    for m, n_src, n_det in ((src_lets_mask_p, src_p_arr.size, nu),
                            (src_lets_mask_z, src_z_arr.size, nv)):
        if m is None:
            m = np.ones((n_src, n_det, nsrc_lets), dtype=bool)
        m = np.asarray(m, dtype=bool)
        if m.shape != (n_src, n_det, nsrc_lets):
            raise ValueError(f"source mask shape {m.shape}: expected "
                             f"{(n_src, n_det, nsrc_lets)}")
        masks.append(np.ascontiguousarray(m))
    return p_lets, z_lets, u_sub, wu, v_sub, wv, masks[0], masks[1]


def _line_chords(chords, p_lets, z_lets, u_sub, wu, v_sub, wv, mask_p,
                 mask_z, DSO, DSD):
    """Average chords(pt_src, pt_trg) over sub-bins and valid sourcelets
    (numpy; memory grows with every factor)."""
    p = p_lets[:, None, None, None, None, None, None, :]
    z = z_lets[None, :, None, None, None, None, :, None]
    u = u_sub[None, None, None, :, None, :, None, None]
    v = v_sub[None, None, :, None, :, None, None, None]
    pt_src = np.stack(np.broadcast_arrays(DSO + 0*p*z, p + 0*z, z + 0*p), -1)
    pt_trg = np.stack(np.broadcast_arrays(DSO - DSD + 0*p*z*u*v, p + u + 0*z*v,
                                          z + v + 0*p*u), -1)
    L = np.einsum('ijvulkzp,l,k->ijvuzp', chords(pt_src, pt_trg), wv, wu)
    # m[ip, iz, iv, iu, lz, lp]: sourcelet pair valid for the bin
    m = (mask_p[:, None, None, :, None, :]
         * mask_z[None, :, :, None, :, None])
    n = m.sum(axis=(-2, -1))
    return np.where(n > 0, (L*m).sum(axis=(-2, -1))/np.maximum(n, 1), 0.0)


@njit(parallel=True, fastmath=True, cache=True)
def _polyhedron_line_kernel(P, V, p_lets, z_lets, u_sub, wu, v_sub, wv,
                            mask_p, mask_z, DSO, DSD, out):
    """out[ip, iz, iv, iu] = mean chord over sub-bins and valid sourcelets.

    For one direction every plane's ray parameter is linear in the
    sourcelet (p, z): t_k = a_k + b_k*p + c_k*z, so a ray costs a few
    multiply-adds per plane; sources whose projected extent misses the
    polyhedron's bounding box are skipped.
    """
    nsrc_p, n_lp = p_lets.shape
    nsrc_z, n_lz = z_lets.shape
    nu, ku = u_sub.shape
    nv, kv = v_sub.shape
    n_pl = P.shape[0]
    n_v = V.shape[0]
    big = 1e30
    for iu in prange(nu):
        a = np.empty(n_pl)
        b = np.empty(n_pl)
        c = np.empty(n_pl)
        kind = np.empty(n_pl, np.int64)
        for iv in range(nv):
            for k_u in range(ku):
                du_ = u_sub[iu, k_u]
                for k_v in range(kv):
                    dv_ = v_sub[iv, k_v]
                    w = wu[k_u]*wv[k_v]
                    dx = -DSD
                    r_len = np.sqrt(dx*dx + du_*du_ + dv_*dv_)
                    for k in range(n_pl):
                        nx = P[k, 0]
                        ny = P[k, 1]
                        nz = P[k, 2]
                        num0 = P[k, 3] - nx*DSO
                        den = nx*dx + ny*du_ + nz*dv_
                        if abs(den) < 1e-12*r_len:
                            kind[k] = 0
                            a[k] = num0
                            b[k] = -ny
                            c[k] = -nz
                        else:
                            kind[k] = 1 if den > 0.0 else -1
                            a[k] = num0/den
                            b[k] = -ny/den
                            c[k] = -nz/den
                    # Bounding box of the polyhedron projected along the ray
                    # onto the source plane
                    plo = big
                    phi = -big
                    zlo = big
                    zhi = -big
                    for i in range(n_v):
                        t = (V[i, 0] - DSO)/dx
                        pp = V[i, 1] - t*du_
                        pz = V[i, 2] - t*dv_
                        plo = min(plo, pp)
                        phi = max(phi, pp)
                        zlo = min(zlo, pz)
                        zhi = max(zhi, pz)
                    for ip in range(nsrc_p):
                        if p_lets[ip, n_lp - 1] < plo or p_lets[ip, 0] > phi:
                            continue
                        for iz in range(nsrc_z):
                            if (z_lets[iz, n_lz - 1] < zlo
                                    or z_lets[iz, 0] > zhi):
                                continue
                            acc = 0.0
                            for lp in range(n_lp):
                                if not mask_p[ip, iu, lp]:
                                    continue
                                pp = p_lets[ip, lp]
                                for lz in range(n_lz):
                                    if not mask_z[iz, iv, lz]:
                                        continue
                                    pz = z_lets[iz, lz]
                                    te = -big
                                    tx = big
                                    for k in range(n_pl):
                                        t = a[k] + b[k]*pp + c[k]*pz
                                        if kind[k] == 1:
                                            tx = min(tx, t)
                                        elif kind[k] == -1:
                                            te = max(te, t)
                                        elif t < 0.0:
                                            tx = -big
                                    if tx > te:
                                        acc += tx - te
                            out[ip, iz, iv, iu] += w*acc*r_len
        # Divide by the number of valid sourcelet pairs
        for ip in range(nsrc_p):
            n_p = 0
            for lp in range(n_lp):
                n_p += mask_p[ip, iu, lp]
            for iz in range(nsrc_z):
                for iv in range(nv):
                    n_z = 0
                    for lz in range(n_lz):
                        n_z += mask_z[iz, iv, lz]
                    if n_p*n_z > 0:
                        out[ip, iz, iv, iu] /= n_p*n_z


def sphere_sino_line(S, nu, nv, src_p_arr, src_z_arr, DSO, DSD, du=1.0,
                     dv=1.0, su=0.0, sv=0.0, n_sub=1, wsrc_p=0.0, wsrc_z=0.0,
                     nsrc_lets=1, src_lets_mask_p=None, src_lets_mask_z=None,
                     rho=1.0):
    """
    Return the line-geometry sinogram of a sphere.

    Parameters
    ----------
    S : (4,) array_like
        Sphere [x0, y0, z0, r] [length].
    nu, nv, src_p_arr, src_z_arr, DSO, DSD, du, dv, su, sv :
        As in vir.proj.dd.dd_fp_line (su, sv in bins).
    n_sub : int, optional
        Gauss nodes per bin and axis; 1 (default) samples the centre.
    wsrc_p, wsrc_z, nsrc_lets, src_lets_mask_p, src_lets_mask_z : optional
        Source widths, sourcelets across a source (rays from their
        centres) and valid sourcelet/bin pairs, as in dd_fp_line.
        Default: point sources.
    rho : float, optional
        Value inside the sphere. Default is 1.

    Returns
    -------
    sino : (nsrc_p, nsrc_z, nv, nu) ndarray
        Line integrals [value*length], averaged over the bin's Gauss nodes
        and its valid sourcelets; 0 where none is valid.
    """
    setup = _line_setup(nu, nv, src_p_arr, src_z_arr, du, dv, su, sv, n_sub,
                        nsrc_lets, wsrc_p, wsrc_z, src_lets_mask_p,
                        src_lets_mask_z)
    return _line_chords(lambda s, t: sphere_chords(S, s, t, rho), *setup,
                        DSO, DSD)


def polyhedron_sino_line(P, nu, nv, src_p_arr, src_z_arr, DSO, DSD, du=1.0,
                         dv=1.0, su=0.0, sv=0.0, n_sub=1, wsrc_p=0.0,
                         wsrc_z=0.0, nsrc_lets=1, src_lets_mask_p=None,
                         src_lets_mask_z=None, rho=1.0):
    """
    Return the line-geometry sinogram of a convex polyhedron.

    Parameters
    ----------
    P : (n_pl, 4) array_like
        Planes [n, d] with the inside n.x <= d.
    nu, nv, src_p_arr, src_z_arr, DSO, DSD, du, dv, su, sv, n_sub, \
wsrc_p, wsrc_z, nsrc_lets, src_lets_mask_p, src_lets_mask_z, rho :
        As in sphere_sino_line.

    Returns
    -------
    sino : (nsrc_p, nsrc_z, nv, nu) ndarray
        Line integrals [value*length] (float64).

    Notes
    -----
    With numba a compiled kernel handles many rays (e.g. 576 sourcelets
    per bin over 10^5 bins); without it the numpy path holds every ray
    in memory at once.
    """
    setup = _line_setup(nu, nv, src_p_arr, src_z_arr, du, dv, su, sv, n_sub,
                        nsrc_lets, wsrc_p, wsrc_z, src_lets_mask_p,
                        src_lets_mask_z)
    P = np.asarray(P, dtype=float)
    if not HAVE_NUMBA:
        return _line_chords(lambda s, t: polyhedron_chords(P, s, t, rho),
                            *setup, DSO, DSD)
    p_lets, z_lets, u_sub, wu, v_sub, wv, mask_p, mask_z = setup
    out = np.zeros((p_lets.shape[0], z_lets.shape[0], nv, nu))
    V = polyhedron_vertices(P)
    if V.shape[0] == 0:
        return out
    _polyhedron_line_kernel(P, V, np.ascontiguousarray(p_lets),
                            np.ascontiguousarray(z_lets),
                            np.ascontiguousarray(u_sub), wu,
                            np.ascontiguousarray(v_sub), wv, mask_p, mask_z,
                            float(DSO), float(DSD), out)
    return rho*out


# ----------------------------------------------------------------------------
# Pixel- and focal-spot-averaged line integrals, general geometry
# ----------------------------------------------------------------------------
def sphere_mean_chords(S, pt_src, pt_det, u_hat, v_hat, du, dv,
                       spot_size=(0.0, 0.0), n_spot=2, n_det=4, rho=1.0):
    """
    Return line integrals through a sphere averaged over each detector
    pixel and over a rectangular focal spot.

    Parameters
    ----------
    S : (4,) array_like
        Sphere [x0, y0, z0, r] [length].
    pt_src : (3,) or (..., 3) array_like
        Focal-spot centres [length].
    pt_det : (nv, nu, 3) array_like
        Pixel centres [length].
    u_hat, v_hat : (3,) array_like
        Detector axes; the focal spot extends along the same axes.
    du, dv : float
        Pixel size [length].
    spot_size : (2,) array_like, optional
        Focal-spot size along u_hat and v_hat [length]. Default is 0.
    n_spot, n_det : int, optional
        Gauss nodes per axis over the spot and over a pixel. Default is 2
        and 4.
    rho : float, optional
        Value inside the sphere. Default is 1.

    Returns
    -------
    sino : pt_src.shape[:-1] + (nv, nu) ndarray
        Mean line integrals [value*length].
    """
    pt_src = np.atleast_2d(np.asarray(pt_src, dtype=float))
    pt_det = np.asarray(pt_det, dtype=float)
    u_hat = np.asarray(u_hat, dtype=float)
    v_hat = np.asarray(v_hat, dtype=float)
    src_shape = pt_src.shape[:-1]
    src_flat = pt_src.reshape(-1, 3)
    nv, nu, _ = pt_det.shape
    det_flat = pt_det.reshape(-1, 3)

    g, w = _gauss(n_det)
    det_off = (du*g[:, None, None]*u_hat
               + dv*g[None, :, None]*v_hat).reshape(-1, 3)
    det_w = np.outer(w, w).ravel()
    g, w = _gauss(n_spot)
    src_off = (spot_size[0]*g[:, None, None]*u_hat
               + spot_size[1]*g[None, :, None]*v_hat).reshape(-1, 3)
    src_w = np.outer(w, w).ravel()

    sino = np.zeros((src_flat.shape[0], nv*nu))
    for d_off, d_w in zip(det_off, det_w):
        for s_off, s_w in zip(src_off, src_w):
            sino += d_w*s_w*sphere_chords(S, (src_flat + s_off)[:, None, :],
                                          (det_flat + d_off)[None, :, :],
                                          rho)
    return sino.reshape(*src_shape, nv, nu)


# ----------------------------------------------------------------------------
# Frustum volumes
# ----------------------------------------------------------------------------
def _detector_grid(det_c, u_arr, v_arr, u_hat, v_hat):
    """Return points det_c + u*u_hat + v*v_hat, (nu, nv, 3)."""
    det_c = np.asarray(det_c, dtype=float)
    if det_c.shape != (3,):
        raise ValueError("det_c must be a single (3,) point")
    u_arr = np.asarray(u_arr, dtype=float)
    v_arr = np.asarray(v_arr, dtype=float)
    return (det_c + u_arr[:, None, None]*np.asarray(u_hat, dtype=float)
            + v_arr[None, :, None]*np.asarray(v_hat, dtype=float))


def _circular_frames(ang_arr, DSO, DSD):
    """Return source, detector centre, u_hat and v_hat per view, (na, 3)."""
    c, s = np.cos(ang_arr), np.sin(ang_arr)
    zero = np.zeros_like(c)
    pt_src = np.column_stack([DSO*c, DSO*s, zero])
    det_c = np.column_stack([-(DSD - DSO)*c, -(DSD - DSO)*s, zero])
    u_hat = np.column_stack([-s, c, zero])
    v_hat = np.tile([0.0, 0.0, 1.0], (ang_arr.size, 1))
    return pt_src, det_c, u_hat, v_hat


def _plane_facing(pt0, pt1, pt2, pt_in):
    """Return the plane through three points, oriented so pt_in is inside."""
    P = plane_from_points(pt0, pt1, pt2)
    flip = np.sum(P[..., :3]*pt_in, axis=-1) > P[..., 3] + EPS
    return np.where(np.asarray(flip)[..., None], -P, P)


def _hull_volume(V):
    """Return the volume of the convex hull of points V (0 if flat)."""
    if len(V) < 4:
        return 0.0
    try:
        return ConvexHull(V).volume
    except QhullError:
        return 0.0


def sphere_frustum_volume(S, pt_src, det_c, u_bnd_arr, v_bnd_arr, u_hat,
                          v_hat, rho=1.0, n_quad=8):
    """
    Return the volume of a sphere inside each pixel's frustum.

    The frustum has its apex at the point source and is cut off by the
    detector plane. V_pix is the integral over the pixel of
    (t_out^3 - t_in^3)/3*cos(psi)/R^2 dA (spherical coordinates about the
    source), computed with n_quad^2 Gauss nodes per pixel.

    Parameters
    ----------
    S : (4,) array_like
        Sphere [x0, y0, z0, r] [length].
    pt_src : (3,) array_like
        Source [length].
    det_c : (3,) array_like
        Detector centre [length].
    u_bnd_arr, v_bnd_arr : (nu + 1,), (nv + 1,) array_like
        Pixel boundaries [length].
    u_hat, v_hat : (3,) array_like
        Detector axes.
    rho : float, optional
        Value inside the sphere. Default is 1.
    n_quad : int, optional
        Gauss nodes per pixel and axis. Default is 8.

    Returns
    -------
    vol : (nv, nu) ndarray
        rho times volume [value*length^3]; sums to rho*4/3*pi*r^3 when the
        detector covers the sphere.
    """
    pt_src = np.asarray(pt_src, dtype=float)
    det_c = np.asarray(det_c, dtype=float)
    u_hat = np.asarray(u_hat, dtype=float)
    v_hat = np.asarray(v_hat, dtype=float)
    pt_c = np.asarray(S[:3], dtype=float)
    r = S[3]
    u_bnd_arr = np.asarray(u_bnd_arr, dtype=float)
    v_bnd_arr = np.asarray(v_bnd_arr, dtype=float)
    du_arr = np.diff(u_bnd_arr)
    dv_arr = np.diff(v_bnd_arr)
    g, w = _gauss(n_quad)
    u_q = (0.5*(u_bnd_arr[:-1] + u_bnd_arr[1:]))[:, None] + du_arr[:, None]*g
    v_q = (0.5*(v_bnd_arr[:-1] + v_bnd_arr[1:]))[:, None] + dv_arr[:, None]*g
    pt_q = (det_c + u_q[:, None, :, None, None]*u_hat
            + v_q[None, :, None, :, None]*v_hat)        # (nu, nv, k, k, 3)
    r_vec = pt_q - pt_src
    R = np.linalg.norm(r_vec, axis=-1)
    r_hat = r_vec/R[..., None]
    n_det = np.cross(u_hat, v_hat)
    n_det /= np.linalg.norm(n_det)
    cos_psi = np.abs(r_hat @ n_det)
    w_c = pt_c - pt_src
    t_c = r_hat @ w_c
    h2 = r*r - (np.sum(w_c*w_c) - t_c*t_c)
    h = np.sqrt(np.clip(h2, 0, None))
    t_in = np.clip(t_c - h, 0, R)
    t_out = np.clip(t_c + h, 0, R)
    f = (t_out**3 - t_in**3)/3*cos_psi/R**2*(h2 > 0)
    vol = (rho*np.einsum('ijkl,k,l->ij', f, w, w)*du_arr[:, None]
           * dv_arr[None, :])                        # (nu, nv)
    return vol.T


def polyhedron_frustum_volume(P, pt_src, det_c, u_bnd_arr, v_bnd_arr, u_hat,
                              v_hat):
    """
    Return the volume of a convex polyhedron inside each pixel's frustum.

    Parameters
    ----------
    P : (n_pl, 4) array_like
        Planes [n, d] with the inside n.x <= d.
    pt_src, det_c, u_bnd_arr, v_bnd_arr, u_hat, v_hat :
        As in sphere_frustum_volume.

    Returns
    -------
    vol : (nv, nu) ndarray
        Volume [length^3].
    """
    P = np.asarray(P, dtype=float)
    pt_src = np.asarray(pt_src, dtype=float)
    u_hat = np.asarray(u_hat, dtype=float)
    v_hat = np.asarray(v_hat, dtype=float)
    nu = len(u_bnd_arr) - 1
    nv = len(v_bnd_arr) - 1

    pt_grid = _detector_grid(det_c, u_bnd_arr, v_bnd_arr, u_hat, v_hat)
    u_lo, u_hi = pt_grid[:, 0, :], pt_grid[:, -1, :]
    v_lo, v_hi = pt_grid[0, :, :], pt_grid[-1, :, :]

    # Orient the frustum planes by the detector axes (a fixed world
    # reference flips them for rotated views)
    P_u = _plane_facing(pt_src, u_lo, u_hi, pt_src + u_hat)
    P_v = _plane_facing(pt_src, v_lo, v_hi, pt_src + v_hat)
    P_det = _plane_facing(u_lo[0], u_hi[0], u_lo[-1], pt_src)

    planes = np.empty((P.shape[0] + 5, 4))
    planes[5:] = P
    planes[4] = P_det
    vol = np.empty((nv, nu))
    for iu in range(nu):
        planes[0] = P_u[iu]
        planes[1] = -P_u[iu + 1]
        for iv in range(nv):
            planes[2] = P_v[iv]
            planes[3] = -P_v[iv + 1]
            vol[iv, iu] = _hull_volume(polyhedron_vertices(planes))
    return vol


def sphere_volume_cone_3d(S, ang_arr, u_bnd_arr, v_bnd_arr, DSO, DSD,
                          rho=1.0, n_quad=8):
    """
    Return the sphere volume in each pixel frustum of a cone-beam scan.

    Parameters
    ----------
    S : (4,) array_like
        Sphere [x0, y0, z0, r] [length].
    ang_arr : (na,) array_like
        Gantry angles [rad].
    u_bnd_arr, v_bnd_arr : (nu + 1,), (nv + 1,) array_like
        Pixel boundaries [length].
    DSO, DSD : float
        Source-to-isocentre and source-to-detector distances [length].
    rho, n_quad : optional
        As in sphere_frustum_volume.

    Returns
    -------
    vol : (na, nv, nu) ndarray
        rho times volume [value*length^3].
    """
    ang_arr = np.atleast_1d(np.asarray(ang_arr, dtype=float))
    frames = _circular_frames(ang_arr, DSO, DSD)
    return np.stack([sphere_frustum_volume(S, pt_src, det_c, u_bnd_arr,
                                           v_bnd_arr, u_hat, v_hat, rho,
                                           n_quad)
                     for pt_src, det_c, u_hat, v_hat in zip(*frames)])


def polyhedron_volume_cone_3d(P, ang_arr, u_bnd_arr, v_bnd_arr, DSO, DSD):
    """
    Return the polyhedron volume in each pixel frustum of a cone-beam scan.

    Parameters
    ----------
    P : (n_pl, 4) array_like
        Planes [n, d] with the inside n.x <= d.
    ang_arr, u_bnd_arr, v_bnd_arr, DSO, DSD :
        As in sphere_volume_cone_3d.

    Returns
    -------
    vol : (na, nv, nu) ndarray
        Volume [length^3].
    """
    ang_arr = np.atleast_1d(np.asarray(ang_arr, dtype=float))
    frames = _circular_frames(ang_arr, DSO, DSD)
    return np.stack([polyhedron_frustum_volume(P, pt_src, det_c, u_bnd_arr,
                                               v_bnd_arr, u_hat, v_hat)
                     for pt_src, det_c, u_hat, v_hat in zip(*frames)])


def sphere_clip_volume(P, S, dirs, weights):
    """
    Return the volume of a sphere inside a convex region.

    Integrates radially from the sphere centre over quadrature directions
    on the unit sphere (e.g. Lebedev). Directions lying exactly in a plane
    through the centre get half weight, so symmetric cases (a plane
    through the centre) are not biased. Converges slowly where planes cut
    the sphere; for pixel frustums sphere_frustum_volume is better.

    Parameters
    ----------
    P : (n_pl, 4) array_like
        Planes [n, d] with the inside n.x <= d.
    S : (4,) array_like
        Sphere [x0, y0, z0, r] [length].
    dirs : (n_q, 3) array_like
        Unit quadrature directions.
    weights : (n_q,) array_like
        Quadrature weights summing to 4*pi.

    Returns
    -------
    vol : float
        Volume [length^3].
    """
    P = np.asarray(P, dtype=float)
    pt_c = np.asarray(S[:3], dtype=float)
    A = np.asarray(dirs) @ P[:, :3].T                    # (n_q, n_pl)
    b = P[:, 3] - P[:, :3] @ pt_c                         # (n_pl,)
    tol = 1e-12
    with np.errstate(divide='ignore', invalid='ignore'):
        t = b[None, :]/A
    r_max = np.min(np.where(A > tol, t, np.inf), axis=1, initial=np.inf)
    r_min = np.max(np.where(A < -tol, t, -np.inf), axis=1, initial=-np.inf)
    par = np.abs(A) <= tol
    w_par = np.prod(np.where(par & (np.abs(b) <= tol), 0.5,
                             np.where(par & (b < 0), 0.0, 1.0)), axis=1)
    r_min = np.maximum(r_min, 0.0)
    r_max = np.minimum(r_max, S[3])
    contrib = np.where(r_max > r_min, r_max**3 - r_min**3, 0.0)
    return float(np.sum(np.asarray(weights)*w_par*contrib)/3.0)
