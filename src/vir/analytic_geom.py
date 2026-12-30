"""
Analytic geometry of points, lines, planes, spheres and polygons: distances,
intersections, areas, solid angles and the etendue of detector pairs.

Every function returns one quantity and broadcasts over leading dimensions:
"..." in a shape stands for any number of leading axes, and the leading
axes of all arguments broadcast together under numpy's rules.

Variables
---------
Stems and affixes follow the package variable library (pt, r_org, r_vec,
P, S, L, C, V, theta, omega, T). Symbols used only here:

    Pg              (..., 4)       plane in general form [A, B, C, D]:
                                   A*x + B*y + C*z = D, any |(A, B, C)| > 0
    Pn              (..., 2, 3)    plane in point-normal form [pt0, n]
    apex            (..., 3)       apex of a pyramid, or a viewing point
    f               (...)          fraction along the line from a polygon's
                                   centre (f = 0) to the apex (f = 1)
    area            (...)          area [length^2]
    x1, x2, y1, y2  (...)          rectangle [x1, x2] x [y1, y2] in a plane
    x1a ... y2b     (...)          rectangles a and b on two parallel planes
    z               (...)          distance between parallel planes [length]
    n_nodes         int            Gauss-Legendre nodes per axis

Working forms
-------------
Each shape has one form that every function takes and returns:

    Plane   P = [nx, ny, nz, d] (Hesse normal form): n.x = d with |n| = 1,
            so the signed distance of a point is one dot product, n.pt - d.
            The inside of the plane is n.x <= d. A general-form plane is
            scaled once with plane_normalize.
    Line    L = [r_org, r_vec], shape (..., 2, 3): points r_org + t*r_vec.
            r_vec may have any length; with r_vec = pt1 - pt0 (from
            line_from_points), t in [0, 1] is the segment pt0 -> pt1 and
            |t2 - t1|*|r_vec| is a chord length.
    Sphere  S = [x0, y0, z0, r].
    Circle  C = [x0, y0, z0, r], lying in the plane that produced it.
    Polygon V, shape (..., n, 3): vertices in order around the polygon
            (either direction).

Conventions
-----------
Angles are in radians, solid angles in steradians, etendue in
[length^2 sr].
"""

import numpy as np


# ----------------------------------------------------------------------------
# Vector helpers
# ----------------------------------------------------------------------------
def _dot(a, b):
    """Dot product over the last axis, broadcasting leading axes."""
    return np.sum(a*b, axis=-1)


def _cross(a, b):
    """Cross product over the last axis (3-vectors); faster than np.cross."""
    ax, ay, az = a[..., 0], a[..., 1], a[..., 2]
    bx, by, bz = b[..., 0], b[..., 1], b[..., 2]
    return np.stack([ay*bz - az*by, az*bx - ax*bz, ax*by - ay*bx], axis=-1)


# ----------------------------------------------------------------------------
# Points and lines
# ----------------------------------------------------------------------------
def points_from_grid(x, y, z):
    """
    Return the points of every combination of x, y and z (outer product).

    Unlike the rest of the module, x, y and z do not broadcast against each
    other: each of their axes becomes its own axis of the result.

    Parameters
    ----------
    x, y, z : scalar or array_like
        Coordinates along each axis [length].

    Returns
    -------
    pt : (x.shape + y.shape + z.shape + (3,)) ndarray
        The points.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    z = np.asarray(z)
    shape = x.shape + y.shape + z.shape

    # x on the leading axes, y in the middle, z on the trailing axes
    nx_dim, nz_dim = x.ndim, z.ndim
    x = np.expand_dims(x, tuple(range(nx_dim, len(shape))))
    y = np.expand_dims(y, tuple(range(0, nx_dim))
                       + tuple(range(len(shape) - nz_dim, len(shape))))
    z = np.expand_dims(z, tuple(range(0, len(shape) - nz_dim)))

    return np.stack([np.broadcast_to(x, shape), np.broadcast_to(y, shape),
                     np.broadcast_to(z, shape)], axis=-1)


def point_point_dist(pt0, pt1):
    """
    Return the distance between points.

    Parameters
    ----------
    pt0, pt1 : (3,) or (..., 3) array_like
        Points [length].

    Returns
    -------
    dist : float or (...) ndarray
        |pt1 - pt0| [length].
    """
    pt0 = np.asarray(pt0, dtype=float)
    pt1 = np.asarray(pt1, dtype=float)
    return np.linalg.norm(pt1 - pt0, axis=-1)


def line_point_dist(L, pt):
    """
    Return the shortest distance from line(s) to point(s).

    Parameters
    ----------
    L : (2, 3) or (..., 2, 3) array_like
        Lines [r_org, r_vec].
    pt : (3,) or (..., 3) array_like
        Points [length].

    Returns
    -------
    dist : float or (...) ndarray
        |r_vec x (r_org - pt)| / |r_vec| [length].
    """
    L = np.asarray(L, dtype=float)
    pt = np.asarray(pt, dtype=float)
    r_org = L[..., 0, :]
    r_vec = L[..., 1, :]
    return (np.linalg.norm(_cross(r_vec, r_org - pt), axis=-1)
            / np.linalg.norm(r_vec, axis=-1))


def line_from_points(pt0, pt1):
    """
    Return the line(s) through two points: pt0 + t*(pt1 - pt0).

    Parameters
    ----------
    pt0, pt1 : (3,) or (..., 3) array_like
        Points at t = 0 and t = 1 [length].

    Returns
    -------
    L : (2, 3) or (..., 2, 3) ndarray
        Lines [pt0, pt1 - pt0].
    """
    pt0, pt1 = np.broadcast_arrays(np.asarray(pt0, dtype=float),
                                   np.asarray(pt1, dtype=float))
    return np.stack([pt0, pt1 - pt0], axis=-2)


# ----------------------------------------------------------------------------
# Planes
# ----------------------------------------------------------------------------
def plane_from_points(pt0, pt1, pt2):
    """
    Return the plane(s) through three points.

    Parameters
    ----------
    pt0, pt1, pt2 : (3,) or (..., 3) array_like
        Points on the plane, not collinear [length].

    Returns
    -------
    P : (4,) or (..., 4) ndarray
        Planes [nx, ny, nz, d] with n.x = d. The unit normal n points along
        (pt1 - pt0) x (pt2 - pt0).
    """
    pt0 = np.asarray(pt0, dtype=float)
    pt1 = np.asarray(pt1, dtype=float)
    pt2 = np.asarray(pt2, dtype=float)

    n = _cross(pt1 - pt0, pt2 - pt0)
    n = n/np.linalg.norm(n, axis=-1, keepdims=True)
    d = _dot(np.broadcast_to(pt0, n.shape), n)
    return np.concatenate([n, d[..., np.newaxis]], axis=-1)


def plane_normalize(Pg):
    """
    Convert plane(s) from general form to Hesse normal form.

    Parameters
    ----------
    Pg : (4,) or (..., 4) array_like
        Planes [A, B, C, D] with A*x + B*y + C*z = D.

    Returns
    -------
    P : (4,) or (..., 4) ndarray
        The same planes as [nx, ny, nz, d] with |n| = 1. The normal keeps its
        direction, so the inside (n.x <= d) is unchanged.
    """
    Pg = np.asarray(Pg, dtype=float)
    return Pg/np.linalg.norm(Pg[..., :3], axis=-1, keepdims=True)


def plane_to_point_normal(Pg):
    """
    Convert plane(s) from general or Hesse form to point-normal form.

    Parameters
    ----------
    Pg : (4,) or (..., 4) array_like
        Planes [A, B, C, D] with A*x + B*y + C*z = D.

    Returns
    -------
    Pn : (2, 3) or (..., 2, 3) ndarray
        Planes [pt0, n] with n.(x - pt0) = 0: n is the unit normal and pt0 is
        the point of the plane nearest the origin, d*n.
    """
    P = plane_normalize(Pg)
    n = P[..., :3]
    return np.stack([n*P[..., 3:], n], axis=-2)


def plane_from_point_normal(Pn):
    """
    Convert plane(s) from point-normal form to Hesse normal form.

    Parameters
    ----------
    Pn : (2, 3) or (..., 2, 3) array_like
        Planes [pt0, n] with n.(x - pt0) = 0; n need not be unit length.

    Returns
    -------
    P : (4,) or (..., 4) ndarray
        Planes [nx, ny, nz, d] with n.x = d and |n| = 1.
    """
    Pn = np.asarray(Pn, dtype=float)
    pt0 = Pn[..., 0, :]
    n = Pn[..., 1, :]
    n = n/np.linalg.norm(n, axis=-1, keepdims=True)
    return np.concatenate([n, _dot(pt0, n)[..., np.newaxis]], axis=-1)


def point_plane_dist(pt, P):
    """
    Return the signed distance from point(s) to plane(s).

    Parameters
    ----------
    pt : (3,) or (..., 3) array_like
        Points [length].
    P : (4,) or (..., 4) array_like
        Planes [nx, ny, nz, d], |n| = 1.

    Returns
    -------
    dist : float or (...) ndarray
        n.pt - d [length]: negative inside the plane (n.x < d).
    """
    pt = np.asarray(pt, dtype=float)
    P = np.asarray(P, dtype=float)
    return _dot(pt, P[..., :3]) - P[..., 3]


def line_plane_inter(L, P):
    """
    Return the point(s) where line(s) meet plane(s).

    Parameters
    ----------
    L : (2, 3) or (..., 2, 3) array_like
        Lines [r_org, r_vec].
    P : (4,) or (..., 4) array_like
        Planes [nx, ny, nz, d]. The result does not depend on |n|, so a
        general-form plane works too.

    Returns
    -------
    pt : (3,) or (..., 3) ndarray
        Intersection points [length]. A line parallel to the plane gives
        NaN; a line lying in the plane gives inf.
    """
    L = np.asarray(L, dtype=float)
    P = np.asarray(P, dtype=float)
    r_org = L[..., 0, :]
    r_vec = L[..., 1, :]
    n = P[..., :3]

    num = P[..., 3] - _dot(r_org, n)
    nv = _dot(r_vec, n)
    num, nv = np.broadcast_arrays(num, nv)

    parallel = nv == 0.0
    t = np.divide(num, nv, out=np.zeros(nv.shape), where=~parallel)
    pt = r_org + r_vec*t[..., np.newaxis]

    in_plane = parallel & (num == 0.0)
    pt = np.where((parallel & ~in_plane)[..., np.newaxis], np.nan, pt)
    return np.where(in_plane[..., np.newaxis], np.inf, pt)


def line_polyhedron_inter(L, P, eps=1e-9):
    """
    Return where line(s) enter and leave a convex polyhedron.

    Parameters
    ----------
    L : (2, 3) or (..., 2, 3) array_like
        Lines [r_org, r_vec].
    P : (n_pl, 4) array_like
        The polyhedron as planes [nx, ny, nz, d] with the inside
        n.x <= d (any |n|).
    eps : float, optional
        A line is parallel to a plane when |r_vec.n| < eps*|r_vec|*|n|.
        Default is 1e-9.

    Returns
    -------
    t_entry, t_exit : () or (...) ndarray
        Line parameters of the entry and exit points; t_exit <= t_entry
        where a line misses. The chord is (t_exit - t_entry)*|r_vec|.
    """
    L = np.asarray(L, dtype=float)
    P = np.asarray(P, dtype=float).reshape(-1, 4)
    r_org = L[..., 0, :]
    r_vec = L[..., 1, :]
    r_len = np.linalg.norm(r_vec, axis=-1)
    t_entry = np.full(r_len.shape, -np.inf)
    t_exit = np.full(r_len.shape, np.inf)
    for plane in P:
        n, d = plane[:3], plane[3]
        num = d - r_org @ n
        den = r_vec @ n
        parallel = np.abs(den) < eps*r_len*np.linalg.norm(n)
        t = np.divide(num, den, out=np.zeros_like(den), where=~parallel)
        t_entry = np.where(~parallel & (den < 0), np.maximum(t_entry, t),
                           t_entry)
        t_exit = np.where(~parallel & (den > 0), np.minimum(t_exit, t),
                          t_exit)
        outside = parallel & (num < 0)
        t_entry = np.where(outside, np.inf, t_entry)
        t_exit = np.where(outside, -np.inf, t_exit)
    return t_entry, t_exit


# ----------------------------------------------------------------------------
# Spheres
# ----------------------------------------------------------------------------
def line_sphere_inter(L, S):
    """
    Return the two points where line(s) meet sphere(s).

    Parameters
    ----------
    L : (2, 3) or (..., 2, 3) array_like
        Lines [r_org, r_vec].
    S : (4,) or (..., 4) array_like
        Spheres [x0, y0, z0, r].

    Returns
    -------
    pt_pair : (2, 3) or (..., 2, 3) ndarray
        The two intersection points, larger t first [length]. NaN where the
        line misses the sphere.
    """
    L = np.asarray(L, dtype=float)
    S = np.asarray(S, dtype=float)
    r_org = L[..., 0, :]
    r_vec = L[..., 1, :]
    to_c = S[..., :3] - r_org

    # |r_org + t*r_vec - c|^2 = r^2  ->  qa*t^2 + qb*t + qc = 0
    qa = _dot(r_vec, r_vec)
    qb = -2.0*_dot(r_vec, to_c)
    qc = _dot(to_c, to_c) - S[..., 3]**2

    with np.errstate(invalid='ignore'):
        root = np.sqrt(qb**2 - 4.0*qa*qc)
    t = np.stack(((-qb + root)/(2.0*qa), (-qb - root)/(2.0*qa)), axis=-1)
    return t[..., np.newaxis]*r_vec[..., np.newaxis, :] \
        + r_org[..., np.newaxis, :]


def plane_sphere_inter(P, S):
    """
    Return the circle(s) where plane(s) cut sphere(s).

    Parameters
    ----------
    P : (4,) or (..., 4) array_like
        Planes [nx, ny, nz, d], |n| = 1.
    S : (4,) or (..., 4) array_like
        Spheres [x0, y0, z0, r].

    Returns
    -------
    C : (4,) or (..., 4) ndarray
        Circles [x0, y0, z0, r]. Where the plane misses the sphere, the
        centre is the sphere centre projected onto the plane and r = 0.
    """
    P = np.asarray(P, dtype=float)
    S = np.asarray(S, dtype=float)
    n = P[..., :3]
    dist = _dot(n, S[..., :3]) - P[..., 3]     # signed centre-plane distance

    r = np.sqrt(np.clip(S[..., 3]**2 - dist**2, 0.0, None))
    centre = S[..., :3] - n*dist[..., np.newaxis]
    lead = np.broadcast_shapes(centre.shape[:-1], r.shape)
    return np.concatenate([np.broadcast_to(centre, lead + (3,)),
                           np.broadcast_to(r, lead)[..., np.newaxis]],
                          axis=-1)


def plane_sphere_inter_radius(P, S):
    """
    Return the radius of the circle(s) where plane(s) cut sphere(s).

    Cheaper than plane_sphere_inter when only the radius is needed.

    Parameters
    ----------
    P : (4,) or (..., 4) array_like
        Planes [nx, ny, nz, d], |n| = 1.
    S : (4,) or (..., 4) array_like
        Spheres [x0, y0, z0, r].

    Returns
    -------
    r : float or (...) ndarray
        Circle radius [length]; 0 where the plane misses the sphere.
    """
    S = np.asarray(S, dtype=float)
    dist = point_plane_dist(S[..., :3], P)
    return np.sqrt(np.clip(S[..., 3]**2 - dist**2, 0.0, None))


def plane_sphere_dist(P, S):
    """
    Return the signed distance from plane(s) to sphere centre(s).

    Parameters
    ----------
    P : (4,) or (..., 4) array_like
        Planes [nx, ny, nz, d], |n| = 1.
    S : (4,) or (..., 4) array_like
        Spheres [x0, y0, z0, r].

    Returns
    -------
    dist : float or (...) ndarray
        n.c - d for sphere centre c [length]: negative inside the plane.
        The gap between the plane and the sphere surface is |dist| - r
        (negative where they intersect).
    """
    S = np.asarray(S, dtype=float)
    return point_plane_dist(S[..., :3], P)


# ----------------------------------------------------------------------------
# Polygons and solid angles
# ----------------------------------------------------------------------------
def polygon_area(V):
    """
    Return the area of planar polygon(s) in 3-D.

    Parameters
    ----------
    V : (n, 3) or (..., n, 3) array_like
        Vertices in order around the polygon (either direction).

    Returns
    -------
    area : float or (...) ndarray
        Half the magnitude of the vector area, summed over the fan of
        triangles (V[0], V[i], V[i+1]) [length^2].
    """
    V = np.asarray(V, dtype=float)
    edge = V[..., 1:, :] - V[..., :1, :]       # edges from the first vertex
    return 0.5*np.linalg.norm(
        _cross(edge[..., :-1, :], edge[..., 1:, :]).sum(axis=-2), axis=-1)


def polygon_center(V):
    """
    Return the centre of polygon(s): the mean of the vertices.

    Parameters
    ----------
    V : (n, 3) or (..., n, 3) array_like
        Vertices.

    Returns
    -------
    pt_c : (3,) or (..., 3) ndarray
        Vertex mean [length]: the area centroid for triangles,
        parallelograms (rectangles included) and regular polygons.
    """
    return np.asarray(V, dtype=float).mean(axis=-2)


def polygon_solid_angle(V, apex=(0.0, 0.0, 0.0)):
    """
    Return the solid angle of planar polygon(s) seen from a point.

    Parameters
    ----------
    V : (n, 3) or (..., n, 3) array_like
        Vertices in order around the polygon (either direction).
    apex : (3,) or (..., 3) array_like, optional
        Viewing points. Default is the origin.

    Returns
    -------
    omega : float or (...) ndarray
        Solid angle [sr].

    Notes
    -----
    The polygon is split into a fan of triangles whose signed solid angles
    are summed (Van Oosterom and Strackee [1]_):

        tan(omega/2) = a.(b x c) / (|a||b||c| + (a.b)|c| + (a.c)|b| + (b.c)|a|)

    The absolute value of the sum is returned, so the vertex order does not
    matter. Valid for any simple planar polygon that does not contain apex.

    References
    ----------
    .. [1] A. Van Oosterom and J. Strackee, "The solid angle of a plane
       triangle", IEEE Trans. Biomed. Eng. 30, 125-126 (1983).
    """
    vec = (np.asarray(V, dtype=float)
           - np.asarray(apex, dtype=float)[..., np.newaxis, :])
    length = np.linalg.norm(vec, axis=-1)        # every vertex length, once
    a, la = vec[..., :1, :], length[..., :1]     # fan origin (first vertex)
    b, lb = vec[..., 1:-1, :], length[..., 1:-1]
    c, lc = vec[..., 2:, :], length[..., 2:]

    num = _dot(a, _cross(b, c))
    den = la*lb*lc + _dot(a, b)*lc + _dot(a, c)*lb + _dot(b, c)*la
    return np.abs(np.sum(2.0*np.arctan2(num, den), axis=-1))


def rect_pyramid_solid_angle(theta1, theta2):
    """
    Return the solid angle of right rectangular pyramid(s) from their apex
    angles.

    Parameters
    ----------
    theta1, theta2 : float or array_like
        Apex angles: the full angles between opposite faces [rad].

    Returns
    -------
    omega : float or ndarray
        Solid angle [sr].
    """
    return 4.0*np.arcsin(np.sin(theta1/2.0)*np.sin(theta2/2.0))


def cone_solid_angle(theta):
    """
    Return the solid angle of right circular cone(s).

    Parameters
    ----------
    theta : float or array_like
        Half-angle between the cone's side and its axis [rad].

    Returns
    -------
    omega : float or ndarray
        Solid angle [sr].
    """
    return 2.0*np.pi*(1.0 - np.cos(theta))


# ----------------------------------------------------------------------------
# Pyramids: an apex and a planar polygon base V
# ----------------------------------------------------------------------------
def pyramid_solid_angle(apex, V, f=1.0):
    """
    Return the solid angle of pyramid base(s), seen from the apex or from a
    point on the line from the base centre to the apex.

    Parameters
    ----------
    apex : (3,) or (..., 3) array_like
        Apex [length].
    V : (n, 3) or (..., n, 3) array_like
        Base vertices in order around the base (either direction).
    f : float or (...) array_like, optional
        Viewing point f*apex + (1 - f)*polygon_center(V): f = 1 (default) is
        the apex, f = 0.5 is halfway.

    Returns
    -------
    omega : float or (...) ndarray
        Solid angle [sr].

    Notes
    -----
    For two parallel detector elements, the f = 0.5 solid angle is the full
    range of accepted directions, but multiplying it by the full element
    area overestimates the acceptance 4-fold; rect_rect_etendue gives it
    exactly.
    """
    V = np.asarray(V, dtype=float)
    apex = np.asarray(apex, dtype=float)
    if np.ndim(f) == 0 and f == 1.0:
        return polygon_solid_angle(V, apex)
    f = np.asarray(f, dtype=float)[..., np.newaxis]
    return polygon_solid_angle(V, f*apex + (1.0 - f)*polygon_center(V))


def pyramid_effective_area(apex, V):
    """
    Return the effective (cross-section) area of pyramid(s).

    Parameters
    ----------
    apex : (3,) or (..., 3) array_like
        Apex [length].
    V : (n, 3) or (..., n, 3) array_like
        Base vertices in order around the base (either direction).

    Returns
    -------
    area : float or (...) ndarray
        Area of the cross-section perpendicular to the ray from the apex to
        the base centre, at the depth of the base vertex nearest the apex
        [length^2]. For a small base this is the base area projected onto
        that ray.

    Notes
    -----
    For two parallel detector elements, the effective area times
    pyramid_solid_angle (apex on the rear element) approximates the pair
    acceptance; rect_rect_etendue gives it exactly.
    """
    apex = np.asarray(apex, dtype=float)
    V = np.asarray(V, dtype=float)

    # Vectors and unit vectors from the apex to each vertex: (..., n, 3)
    vec = V - apex[..., np.newaxis, :]
    length = np.linalg.norm(vec, axis=-1)
    vec_hat = vec/length[..., np.newaxis]

    # Unit ray from the apex to the base centre
    c_vec = polygon_center(V) - apex
    c_hat = c_vec/np.linalg.norm(c_vec, axis=-1, keepdims=True)

    # Depth of the vertex nearest the apex, measured along that ray
    i_near = np.argmin(length, axis=-1)[..., np.newaxis, np.newaxis]
    near_vec = np.take_along_axis(vec, i_near, axis=-2)[..., 0, :]
    depth = _dot(near_vec, c_hat)

    # Cross-section vertices relative to the apex (area ignores the offset)
    scale = depth[..., np.newaxis]/_dot(vec_hat, c_hat[..., np.newaxis, :])
    return polygon_area(vec_hat*scale[..., np.newaxis])


def pyramid_apex_angles(apex, V):
    """
    Return the two apex angles of quadrilateral pyramid(s).

    Parameters
    ----------
    apex : (3,) or (..., 3) array_like
        Apex [length].
    V : (4, 3) or (..., 4, 3) array_like
        Base vertices [v0, v1, v2, v3] in order around the base.

    Returns
    -------
    theta1 : float or (...) ndarray
        Angle between the rays to the midpoints of edges v0-v1 and v2-v3
        [rad].
    theta2 : float or (...) ndarray
        Angle between the rays to the midpoints of edges v1-v2 and v3-v0
        [rad].

    Notes
    -----
    For right rectangular pyramids, rect_pyramid_solid_angle(theta1, theta2)
    is the solid angle.
    """
    apex = np.asarray(apex, dtype=float)[..., np.newaxis, :]
    V = np.asarray(V, dtype=float)

    # Unit rays to the edge midpoints, edges (0-1, 1-2, 2-3, 3-0): (..., 4, 3)
    mid = 0.5*(V + np.roll(V, -1, axis=-2)) - apex
    mid = mid/np.linalg.norm(mid, axis=-1, keepdims=True)

    cos_theta = np.clip(_dot(mid[..., :2, :], mid[..., 2:, :]), -1.0, 1.0)
    theta = np.arccos(cos_theta)
    return theta[..., 0], theta[..., 1]


# ----------------------------------------------------------------------------
# Rectangles: exact solid angle and etendue
# ----------------------------------------------------------------------------
def rect_solid_angle(x1, x2, y1, y2, z):
    """
    Return the solid angle of rectangle(s) seen from the origin.

    Parameters
    ----------
    x1, x2, y1, y2 : float or array_like
        Rectangle [x1, x2] x [y1, y2] in the plane at distance z, whose
        normal is the z axis; it may be anywhere in that plane [length].
    z : float or array_like
        Distance from the origin to the plane [length].

    Returns
    -------
    omega : float or ndarray
        Solid angle [sr].

    Notes
    -----
    Exact: the sum over the corners of +/- atan(x*y/(z*sqrt(x^2 + y^2 + z^2))).
    """
    def corner(x, y):
        """Signed solid angle of the corner at (x, y)."""
        return np.arctan2(x*y, z*np.sqrt(x*x + y*y + z*z))
    return corner(x2, y2) - corner(x1, y2) - corner(x2, y1) + corner(x1, y1)


def rect_projected_solid_angle(x1, x2, y1, y2, z):
    """
    Return the projected solid angle of rectangle(s), seen from the origin
    by a surface parallel to them.

    Parameters
    ----------
    x1, x2, y1, y2 : float or array_like
        Rectangle [x1, x2] x [y1, y2] in the plane at distance z, whose
        normal is the z axis [length].
    z : float or array_like
        Distance from the origin to the plane [length].

    Returns
    -------
    omega_p : float or ndarray
        Integral of cos(theta) d(omega), theta from the z axis [sr].

    Notes
    -----
    Equal to the integral of z^2/r^4 over the rectangle: pi times the
    point-to-rectangle view factor. Exact.
    """
    # Each square root depends on one coordinate, so four cover all corners
    z2 = z*z
    sx1, sx2 = np.sqrt(x1*x1 + z2), np.sqrt(x2*x2 + z2)
    sy1, sy2 = np.sqrt(y1*y1 + z2), np.sqrt(y2*y2 + z2)

    def corner(x, sx, y, sy):
        """Corner term of the projected solid angle."""
        return x/sx*np.arctan(y/sx) + y/sy*np.arctan(x/sy)
    return 0.5*(corner(x2, sx2, y2, sy2) - corner(x1, sx1, y2, sy2)
                - corner(x2, sx2, y1, sy1) + corner(x1, sx1, y1, sy1))


def rect_rect_etendue(x1a, x2a, y1a, y2a, x1b, x2b, y1b, y2b, z, n_nodes=4):
    """
    Return the etendue (geometric acceptance) of pairs of parallel
    rectangles.

    Parameters
    ----------
    x1a, x2a, y1a, y2a : float or array_like
        Rectangle a, [x1a, x2a] x [y1a, y2a], in one plane [length].
    x1b, x2b, y1b, y2b : float or array_like
        Rectangle b, [x1b, x2b] x [y1b, y2b], in the parallel plane, in the
        same (x, y) coordinates as a [length].
    z : float or array_like
        Distance between the two planes [length].
    n_nodes : int, optional
        Gauss-Legendre nodes per axis on rectangle a. Default is 4.

    Returns
    -------
    T : float or ndarray
        Integral over a and b of cos(theta_a)*cos(theta_b)/r^2
        [length^2 sr].

    Notes
    -----
    A particle flux I [per area per sr per s], uniform over the directions
    involved, gives I*T particles per second through both rectangles.

    The integral over b is exact (rect_projected_solid_angle); the integral
    over a uses n_nodes x n_nodes Gauss-Legendre points, exact to machine
    precision when the rectangles are small compared with z. For elements
    about 1/100 of z apart, n_nodes=2 (relative error ~1e-10) or n_nodes=3
    (~1e-14) is 3.5x or 2x faster than the default.
    """
    node, weight = np.polynomial.legendre.leggauss(n_nodes)
    node = 0.5*node
    weight = 0.5*weight

    x1a, x2a, y1a, y2a, x1b, x2b, y1b, y2b, z = (
        np.asarray(q, dtype=float)[..., np.newaxis, np.newaxis]
        for q in (x1a, x2a, y1a, y2a, x1b, x2b, y1b, y2b, z))
    dxa = x2a - x1a
    dya = y2a - y1a

    # Gauss points on rectangle a: (..., n_nodes, n_nodes)
    xq = 0.5*(x1a + x2a) + dxa*node[:, np.newaxis]
    yq = 0.5*(y1a + y2a) + dya*node[np.newaxis, :]

    omega_p = rect_projected_solid_angle(x1b - xq, x2b - xq, y1b - yq,
                                         y2b - yq, z)
    return (np.einsum('...ij,i,j->...', omega_p, weight, weight)
            * (dxa*dya)[..., 0, 0])
