#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Sep 25 14:17:49 2020

@author: vargasp

Analytic geometry helpers: points, lines, planes, spheres, solid angles and
the etendue (acceptance) of pairs of detector elements.

Conventions used throughout
---------------------------
Plane       P = [A, B, C, D] meaning  A*x + B*y + C*z = D   (normal n = P[:3]).
            This matches plane_params() and analytic_sino (n.x <= d inside).
Line        L = [p0, v] stacked as (..., 2, 3): points p0 + t*v.
Sphere      S = [a, b, c, r]:  (x-a)^2 + (y-b)^2 + (z-c)^2 = r^2.
Angles      radians; solid angles in steradians.

Revised 2026-11-28:
  - sphere_plane_inter and sphere_plane_inter_dist used A*x+B*y+C*z+D = 0,
    the opposite sign to plane_params(); with a plane from plane_params the
    circle centre came out on the wrong side. Both now use  n.x = D.
  - plane_line_inter now does what its docstring said: a parallel line gives
    NaN coordinates, a line lying in the plane gives inf (previously reversed,
    and mixed inf/NaN within one point).
  - pyramid_sa / sa_ba_pym gave 4*pi - Omega when the base vertices were
    listed clockwise as seen from the apex. All polygon solid angles now use
    polygon_solid_angle(), which is vectorised and independent of vertex order.
  - parametric_line broadcasts p0 and p1 both ways.
  - New, exact and vectorised: rect_solid_angle, rect_projected_solid_angle,
    parallel_rect_etendue (used by PyramidGeom for the detector acceptance).
  - Dead plotting code removed; da_pyrmaid kept as an alias of da_pyramid.
"""

import numpy as np


##############################################################################
# Points and lines
##############################################################################

def broadcast_pts(X, Y, Z):
    """
    Array of 3D points from every combination of X, Y and Z coordinates.

    The output shape is X.shape + Y.shape + Z.shape + (3,), i.e. an outer
    product: each axis of X, Y and Z becomes its own axis of the result.

    Parameters
    ----------
    X, Y, Z : scalar or array_like
        Coordinates along x, y and z.

    Returns
    -------
    (3,) or (..., 3) ndarray
        The combined coordinate points.
    """
    X = np.asarray(X)
    Y = np.asarray(Y)
    Z = np.asarray(Z)

    s = X.shape + Y.shape + Z.shape

    # Place X on the leading axes, Y in the middle and Z on the trailing axes
    nx, nz = X.ndim, Z.ndim
    X = np.expand_dims(X, tuple(range(nx, len(s))))
    Y = np.expand_dims(Y, tuple(range(0, nx)) + tuple(range(len(s) - nz, len(s))))
    Z = np.expand_dims(Z, tuple(range(0, len(s) - nz)))

    return np.stack([np.broadcast_to(X, s), np.broadcast_to(Y, s),
                     np.broadcast_to(Z, s)], axis=-1)


def pts_dist(Pts):
    """
    Euclidean distance between pairs of points.

    Parameters
    ----------
    Pts : (2, 3) or (..., 2, 3) ndarray
        The two points of each pair.

    Returns
    -------
    float or (...) ndarray
    """
    return np.linalg.norm(Pts[..., 0, :] - Pts[..., 1, :], axis=-1)


def line_pt_dist(L, p0):
    """
    Shortest distance between line(s) and a point.

    Parameters
    ----------
    L : (2, 3) or (..., 2, 3) ndarray
        Parametric lines [point, direction].
    p0 : (3,) array_like
        The point.

    Returns
    -------
    float or (...) ndarray
    """
    v0 = L[..., 0, :]
    v1 = L[..., 1, :]
    return np.linalg.norm(np.cross(v1, v0 - p0), axis=-1)/np.linalg.norm(v1, axis=-1)


def parametric_line(p0, p1):
    """
    Parametric line(s) through two points: p0 + t*(p1 - p0).

    Parameters
    ----------
    p0, p1 : (3,) or (..., 3) array_like
        Start and end points; shapes broadcast against each other.

    Returns
    -------
    (2, 3) or (..., 2, 3) ndarray
        [p0, p1 - p0] for each line.
    """
    p0, p1 = np.broadcast_arrays(np.asarray(p0, dtype=float),
                                 np.asarray(p1, dtype=float))
    return np.stack([p0, p1 - p0], -2)


##############################################################################
# Planes and spheres
##############################################################################

def plane_params(p0, p1, p2):
    """
    Plane [A, B, C, D] with A*x + B*y + C*z = D through three points.

    The normal is (p1 - p0) x (p2 - p0) (not normalised).

    Returns
    -------
    (4,) ndarray
    """
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)

    normal = np.cross(p1 - p0, p2 - p0)
    return np.append(normal, p0.dot(normal))


def plane_line_inter(L, P):
    """
    Intersection point(s) of line(s) and a plane.

    Parameters
    ----------
    L : (2, 3) or (..., 2, 3) ndarray
        Parametric lines [point, direction].
    P : (4,) array_like
        Plane [A, B, C, D] with A*x + B*y + C*z = D.

    Returns
    -------
    (3,) or (..., 3) ndarray
        Intersection coordinates. A line parallel to the plane (no
        intersection) gives NaN; a line lying in the plane gives inf.
    """
    L = np.asarray(L, dtype=float)
    P = np.asarray(P, dtype=float)

    nv0 = L[..., 0, :] @ P[:3]
    nv1 = L[..., 1, :] @ P[:3]
    num = P[3] - nv0

    parallel = nv1 == 0.0
    t = np.divide(num, nv1, out=np.zeros(np.shape(num)), where=~parallel)
    Pts = L[..., 0, :] + L[..., 1, :]*t[..., np.newaxis]

    in_plane = parallel & (num == 0.0)
    Pts = np.where((parallel & ~in_plane)[..., np.newaxis], np.nan, Pts)
    Pts = np.where(in_plane[..., np.newaxis], np.inf, Pts)
    return Pts


def sphere_line_inter(L, S):
    """
    Intersection points of line(s) and a sphere.

    Parameters
    ----------
    L : (2, 3) or (..., 2, 3) ndarray
        Parametric lines [point, direction].
    S : (4,) array_like
        Sphere [a, b, c, r].

    Returns
    -------
    (2, 3) or (..., 2, 3) ndarray
        The two intersection points (far root first). NaN where the line
        misses the sphere.
    """
    L = np.asarray(L, dtype=float)
    S = np.asarray(S, dtype=float)

    p0 = L[..., 0, :]
    v = L[..., 1, :]
    dSL = S[:3] - p0

    # |p0 + t v - c|^2 = r^2  ->  a t^2 + b t + c = 0
    qa = np.sum(v*v, axis=-1)
    qb = -2.0*np.sum(v*dSL, axis=-1)
    qc = np.sum(dSL*dSL, axis=-1) - S[3]**2

    with np.errstate(invalid='ignore'):
        term = np.sqrt(qb**2 - 4.0*qa*qc)
    roots = np.stack(((-qb + term)/(2.0*qa), (-qb - term)/(2.0*qa)), axis=-1)

    return roots[..., np.newaxis]*v[..., np.newaxis, :] + p0[..., np.newaxis, :]


def sphere_plane_inter(P, S):
    """
    Circle where a sphere meets plane(s).

    Parameters
    ----------
    P : (4,) or (nPlanes, 4) array_like
        Planes [A, B, C, D] with A*x + B*y + C*z = D.
    S : (4,) array_like
        Sphere [x0, y0, z0, r].

    Returns
    -------
    (4,) or (nPlanes, 4) ndarray
        Circle centre and radius (x, y, z, r). If the plane misses the sphere,
        the centre is the projection of the sphere centre onto the plane and
        r = 0.
    """
    P = np.atleast_2d(np.asarray(P, dtype=float))
    S = np.asarray(S, dtype=float)

    N = np.sum(P[:, :3]**2, axis=1)
    Pt = P[:, :3] @ S[:3] - P[:, 3]          # signed distance * |n|
    d = np.abs(Pt)/np.sqrt(N)

    with np.errstate(invalid='ignore'):
        r = np.sqrt(S[3]**2 - d**2)
    r = np.nan_to_num(r)

    centre = S[:3] - P[:, :3]*(Pt/N)[:, np.newaxis]
    return np.squeeze(np.column_stack((centre, r)))


def sphere_plane_inter_dist(P, S):
    """
    Radius of the circle where a sphere meets a plane, and the distance from
    the sphere centre to the plane.

    Parameters
    ----------
    P : (4,) array_like
        Plane [A, B, C, D] with A*x + B*y + C*z = D.
    S : (4,) array_like
        Sphere [x0, y0, z0, r].

    Returns
    -------
    r : float
        Circle radius (NaN if the plane misses the sphere).
    d : float
        Distance from the sphere centre to the plane.
    """
    P = np.asarray(P, dtype=float)
    S = np.asarray(S, dtype=float)

    d = np.abs(P[:3] @ S[:3] - P[3])/np.linalg.norm(P[:3])
    with np.errstate(invalid='ignore'):
        return np.sqrt(S[3]**2 - d**2), d


##############################################################################
# Polygons and solid angles
##############################################################################

def polygon_area(pB):
    """
    Area of planar polygon(s) in 3D.

    Parameters
    ----------
    pB : (n, 3) or (..., n, 3) array_like
        Vertices in order around the polygon (either direction).

    Returns
    -------
    float or (...) ndarray
    """
    pB = np.asarray(pB, dtype=float)
    # Half the magnitude of the vector area sum(p_i x p_{i+1})
    return 0.5*np.linalg.norm(np.cross(pB, np.roll(pB, -1, axis=-2)).sum(axis=-2),
                              axis=-1)


def polygon_solid_angle(verts, apex=(0.0, 0.0, 0.0)):
    """
    Solid angle subtended at apex by planar polygon(s).

    Splits the polygon into a fan of triangles and sums their signed solid
    angles (Van Oosterom & Strackee 1983):
        tan(Omega/2) = a.(b x c) / (|a||b||c| + (a.b)|c| + (a.c)|b| + (b.c)|a|)
    The absolute value of the sum is returned, so the vertex order does not
    matter. Valid for any simple (non self-intersecting) planar polygon that
    does not contain the apex.

    Parameters
    ----------
    verts : (n, 3) or (..., n, 3) array_like
        Polygon vertices in order around the polygon.
    apex : (3,) or (..., 3) array_like
        Viewing point(s).

    Returns
    -------
    float or (...) ndarray [sr]
    """
    v = np.asarray(verts, dtype=float) - np.asarray(apex, dtype=float)[..., np.newaxis, :]
    a = v[..., :1, :]           # fan origin (first vertex)
    b = v[..., 1:-1, :]
    c = v[..., 2:, :]

    la = np.linalg.norm(a, axis=-1)
    lb = np.linalg.norm(b, axis=-1)
    lc = np.linalg.norm(c, axis=-1)
    num = np.sum(a*np.cross(b, c), axis=-1)
    den = (la*lb*lc + np.sum(a*b, axis=-1)*lc + np.sum(a*c, axis=-1)*lb
           + np.sum(b*c, axis=-1)*la)
    return np.abs(np.sum(2.0*np.arctan2(num, den), axis=-1))


def pyramid_sa(x, y, z):
    """
    Solid angle of a pyramid with apex at the origin and an n-sided planar
    base whose vertex directions are (x, y, z), listed in order around the base.

    Wrapper around polygon_solid_angle (the vectors need not be unit length).
    """
    return polygon_solid_angle(np.stack([np.asarray(x), np.asarray(y),
                                         np.asarray(z)], axis=-1))


def sa_pyramid(angle1, angle2):
    """
    Solid angle of a right rectangular pyramid with apex angles angle1 and
    angle2 (full angles between opposite faces) [rad].
    """
    return 4.0*np.arcsin(np.sin(angle1/2.0)*np.sin(angle2/2.0))


def da_pyramid(apex, b1, b2, b3, b4):
    """
    Apex angles of a quadrilateral pyramid: the angles between the rays to the
    midpoints of opposite base edges (b1b2 vs b3b4 and b2b3 vs b4b1).
    Use with sa_pyramid for right rectangular pyramids.
    """
    apex = np.asarray(apex, dtype=float)
    b1, b2, b3, b4 = (np.asarray(b, dtype=float) for b in (b1, b2, b3, b4))

    a12 = (b1 + b2)/2 - apex
    a23 = (b2 + b3)/2 - apex
    a34 = (b3 + b4)/2 - apex
    a41 = (b4 + b1)/2 - apex

    def ang(u, w):
        c = np.dot(u, w)/np.linalg.norm(u)/np.linalg.norm(w)
        return np.arccos(np.clip(c, -1.0, 1.0))

    return ang(a12, a34), ang(a23, a41)


da_pyrmaid = da_pyramid   # old (misspelled) name


def sa_cone(angle):
    """
    Solid angle of a right circular cone.

    Parameters
    ----------
    angle : float or ndarray
        Half-angle between the cone's side and its axis [rad].

    Returns
    -------
    float or ndarray [sr]
    """
    return 2.0*np.pi*(1.0 - np.cos(angle))


def sa_ba_pym(pa, pb1, pb2, pb3, pb4, f=None):
    """
    Base area, effective area and solid angle(s) of a quadrilateral pyramid.

    Parameters
    ----------
    pa : (3,) array_like
        Apex.
    pb1, pb2, pb3, pb4 : (3,) array_like
        Base vertices, in order around the base (either direction).
    f : float, optional
        If given, also return the solid angle of the base seen from the point
        f*pa + (1-f)*pc on the line from the base centroid pc to the apex
        (f = 1 is the apex, f = 0.5 is halfway).

    Returns
    -------
    Area : float
        Area of the base [units^2].
    Eff_Area : float
        Area of the pyramid's cross-section perpendicular to the apex-centroid
        ray, taken at the depth of the base vertex nearest the apex. For a
        small base this is the base area projected onto that ray.
    SA1 : float
        Solid angle of the base seen from the apex [sr].
    SA2 : float or None
        Solid angle seen from the point set by f [sr] (None if f is None).

    Notes
    -----
    For two parallel detector elements, Eff_Area*SA1 (apex on the rear
    element) is a good approximation to the pair acceptance. The f = 0.5
    solid angle is the full range of accepted directions, but it must NOT be
    multiplied by the full element area (that is 4x too large); see
    parallel_rect_etendue for the exact acceptance.
    """
    pa = np.asarray(pa, dtype=float)
    pB = np.vstack([pb1, pb2, pb3, pb4]).astype(float)

    # Base vectors and unit vectors from the apex
    vB = pB - pa
    vB_mag = np.linalg.norm(vB, axis=1)
    vB_unit = vB/vB_mag[:, np.newaxis]

    # Centroid ray
    pc = pB.mean(axis=0)
    vc_unit = (pc - pa)/np.linalg.norm(pc - pa)

    # Cross-section perpendicular to the centroid ray at the depth of the
    # base vertex nearest the apex
    depth = np.dot(vB[np.argmin(vB_mag), :], vc_unit)
    vEB = vB_unit*(depth/(vB_unit @ vc_unit))[:, np.newaxis]

    Area = polygon_area(pB)
    Eff_Area = polygon_area(vEB + pa)
    SA1 = polygon_solid_angle(pB, pa)
    SA2 = None if f is None else polygon_solid_angle(pB, f*pa + (1.0 - f)*pc)

    return Area, Eff_Area, SA1, SA2


##############################################################################
# Rectangles: exact solid angle and etendue (vectorised)
##############################################################################

def rect_solid_angle(x1, x2, y1, y2, z):
    """
    Solid angle of the rectangle [x1, x2] x [y1, y2] lying in the plane at
    distance z, seen from the origin (the plane's normal is the z axis).

    Exact: Omega = sum over corners of +/- atan(x*y / (z*sqrt(x^2+y^2+z^2))).
    The rectangle may be anywhere in its plane. All arguments broadcast.
    """
    def g(x, y):
        return np.arctan2(x*y, z*np.sqrt(x*x + y*y + z*z))
    return g(x2, y2) - g(x1, y2) - g(x2, y1) + g(x1, y1)


def rect_projected_solid_angle(x1, x2, y1, y2, z):
    """
    Projected solid angle  integral of cos(theta) dOmega  of the rectangle
    [x1, x2] x [y1, y2] in the plane at distance z, seen from the origin by a
    surface parallel to that plane (theta measured from the z axis).

    Equal to integral of z^2/r^4 dA over the rectangle, i.e. pi times the
    point-to-rectangle view factor. Exact; all arguments broadcast.
    """
    def g(x, y):
        sx = np.sqrt(x*x + z*z)
        sy = np.sqrt(y*y + z*z)
        return 0.5*(x/sx*np.arctan(y/sx) + y/sy*np.arctan(x/sy))
    return g(x2, y2) - g(x1, y2) - g(x2, y1) + g(x1, y1)


def parallel_rect_etendue(u1a, u2a, v1a, v2a, u1b, u2b, v1b, v2b, D, nodes=4):
    """
    Etendue (geometric acceptance) of two parallel rectangles a distance D
    apart:
        T = integral over A integral over B of cos(theta_a) cos(theta_b) / r^2 dB dA
    in [length^2 sr]. A particle flux of I [per area per sr per s] that is
    uniform over the directions involved gives I*T particles per second
    crossing both rectangles.

    Rectangle A is [u1a, u2a] x [v1a, v2a] in one plane and rectangle B is
    [u1b, u2b] x [v1b, v2b] in the parallel plane, in shared (u, v)
    coordinates.

    The integral over B is done exactly (rect_projected_solid_angle); the
    integral over A uses nodes x nodes Gauss-Legendre points, which is exact
    to machine precision when the rectangles are small compared with D. All
    rectangle arguments broadcast.
    """
    g, w = np.polynomial.legendre.leggauss(nodes)
    g = 0.5*g
    w = 0.5*w

    u1a, u2a, v1a, v2a, u1b, u2b, v1b, v2b = (
        np.asarray(x, dtype=float)[..., None, None]
        for x in (u1a, u2a, v1a, v2a, u1b, u2b, v1b, v2b))
    du = u2a - u1a
    dv = v2a - v1a
    # Gauss points on rectangle A: (..., nodes, nodes)
    uq = 0.5*(u1a + u2a) + du*g[:, None]
    vq = 0.5*(v1a + v2a) + dv*g[None, :]

    psa = rect_projected_solid_angle(u1b - uq, u2b - uq, v1b - vq, v2b - vq, D)
    return np.einsum('...ij,i,j->...', psa, w, w)*(du*dv)[..., 0, 0]
