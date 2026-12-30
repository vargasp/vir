"""Tests for vir.phantoms and vir.polyfit2d."""

import numpy as np
import pytest

import vir
from vir import phantoms


def test_voxelize_spheres_sums_values_and_volumes():
    spheres = [[2.0, -1.0, 0.5, 2.5, 1.0], [-3.0, 3.0, -1.0, 1.5, 2.0]]
    img = phantoms.voxelize_spheres(spheres, (24, 24, 16), 0.5)
    vol = 4/3*np.pi*(2.5**3 + 2*1.5**3)
    assert img.sum()*0.5**3 == pytest.approx(vol, rel=1e-3)
    one = phantoms.voxelize_sphere(spheres[0][:4], (24, 24, 16), 0.5)
    assert one.max() == 1.0


def test_voxelize_circle_area():
    img = phantoms.voxelize_circle((1.0, -2.0, 4.0), (30, 30), 0.5, rho=3.0)
    assert img.sum()*0.25 == pytest.approx(3.0*np.pi*16, rel=1e-4)


def test_phantom_class():
    ph = phantoms.Phantom([[1.0, -2.0, 0.5, 3.0, 1.0],
                           [-3.0, 2.0, -1.0, 2.0, 2.0]])
    lo, hi = ph.extent()
    assert np.allclose(lo, (-5, -5, -3)) and np.allclose(hi, (4, 4, 3.5))
    assert np.array_equal(ph.min_detector(0.7, pow2=False), (13, 10))
    assert np.array_equal(ph.min_detector(0.7), (16, 16))
    assert ph.voxelize((16, 16, 12)).shape == (16, 16, 12)
    assert phantoms.Phantom().n_s == 0
    with pytest.raises(ValueError, match="n_s, 5"):
        phantoms.Phantom([[1, 2, 3, 4]])


def test_polyfit2d_recovers_surface():
    x = np.linspace(-1, 1, 7)
    y = np.linspace(0, 2, 5)
    X, Y = np.meshgrid(x, y, indexing='ij')
    z = 1 + 2*X - 3*Y**2 + 0.5*X*Y
    coef = vir.polyfit2d(x, y, z, 1, 2)[0].reshape(2, 3)
    assert np.allclose(coef, [[1, 0, -3], [2, 0.5, 0]], atol=1e-10)
    coef = vir.polyfit2d(x, y, z, 2, 2, order=2)[0].reshape(3, 3)
    assert coef[2, 2] == 0 and coef[1, 2] == 0


# ---- convex polyhedra and triangle meshes ----------------------------------
def _box_planes(lo, hi):
    eye = np.eye(3)
    return np.vstack([np.c_[eye, hi], np.c_[-eye, -np.asarray(lo)]])


def _box_mesh(lo, hi):
    """12 outward triangles of an axis-aligned box."""
    c = np.array([[lo[0] if i & 1 == 0 else hi[0],
                   lo[1] if i & 2 == 0 else hi[1],
                   lo[2] if i & 4 == 0 else hi[2]] for i in range(8)])
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3),
             (0, 4, 6, 2), (1, 3, 7, 5)]
    return c[np.array([t for a, b, cc, d in quads
                       for t in ((a, b, cc), (a, cc, d))])]


def _box_fractions(lo, hi, shape):
    out = np.ones(shape)
    for ax, n in enumerate(shape):
        b = np.arange(n + 1) - n/2
        f = np.clip(np.minimum(b[1:], hi[ax]) - np.maximum(b[:-1], lo[ax]),
                    0, 1)
        sl = [None]*3
        sl[ax] = slice(None)
        out = out*f[tuple(sl)]
    return out


def test_voxelize_polyhedron_box_is_exact():
    lo, hi = (-2.3, -1.1, -3.05), (1.7, 2.45, 0.6)
    vol = phantoms.voxelize_polyhedron(_box_planes(lo, hi), (8, 8, 8))
    assert np.allclose(vol, _box_fractions(lo, hi, (8, 8, 8)), atol=1e-6)


def test_voxelize_polyhedron_tetrahedron_volume():
    v = 3.7*np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]) - 1.3
    c = v.mean(0)
    P = []
    for f in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        n = np.cross(v[f[1]] - v[f[0]], v[f[2]] - v[f[0]])
        if n @ (c - v[f[0]]) > 0:
            n = -n
        P.append(np.r_[n, n @ v[f[0]]])
    vol = phantoms.voxelize_polyhedron(P, (8, 8, 8), rho=2.0)
    assert vol.sum() == pytest.approx(2.0*3.7**3/6, rel=1e-5)


def test_voxelize_mesh_box_matches_exact_fractions():
    # x, y faces on multiples of 1/n_sub: the midpoint rule is then exact
    lo, hi = (-2.25, -1.5, -3.05), (1.75, 2.0, 0.6)
    tri = _box_mesh(lo, hi)
    assert phantoms.mesh_volume(tri) == pytest.approx(4*3.5*3.65)
    vol = phantoms.voxelize_mesh(tri, (8, 8, 8), n_sub=4)
    assert np.allclose(vol, _box_fractions(lo, hi, (8, 8, 8)), atol=1e-6)
    flipped = phantoms.voxelize_mesh(tri[:, ::-1], (8, 8, 8), n_sub=4)
    assert phantoms.mesh_volume(tri[:, ::-1]) < 0
    assert np.allclose(flipped, vol)                 # inward mesh works


def test_voxelize_mesh_matches_polyhedron():
    lo, hi = (-2.3, -1.1, -3.05), (1.7, 2.45, 0.6)
    n_sub = 8
    mesh = phantoms.voxelize_mesh(_box_mesh(lo, hi), (8, 8, 8), n_sub=n_sub)
    poly = phantoms.voxelize_polyhedron(_box_planes(lo, hi), (8, 8, 8))
    # midpoint rule in x, y: each face is placed to within 1/(2 n_sub) voxel
    size = np.subtract(hi, lo)
    tol = np.sum(size.prod()/size[:2])/n_sub
    assert abs(mesh.sum() - poly.sum()) <= tol
    assert np.abs(mesh - poly).max() <= 1/n_sub + 1e-6
    assert np.allclose(mesh[poly > 0.999], 1.0)        # full voxels exact
