"""
Example: vir.analytic_geom, with its exact results checked against brute
force.

Run from a shell:

    python vir_analytic_geom.py [OUT_DIR] [--show]

It writes analytic_geom.png to OUT_DIR (default: ./figures) and checks the
numbers behind it, exiting with status 1 if a check fails.

Shapes are arrays: a line L is (2, 3) [r_org, r_vec], a plane P is
(4,) [a, b, c, d] with a x + b y + c z = d (unit normal), a sphere S is
(4,) [x, y, z, r], a polygon V is (n, 3) vertices. Every function
broadcasts over leading axes, so many shapes are handled in one call.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

from vir import analytic_geom as ag
from _example import Example

EX = Example(sys.argv[1:])
RNG = np.random.default_rng(7)


def sphere_wire(ax, S, colour="grey"):
    """Draw a sphere as a wire frame."""
    u, v = np.mgrid[0:2*np.pi:24j, 0:np.pi:12j]
    ax.plot_wireframe(S[0] + S[3]*np.cos(u)*np.sin(v),
                      S[1] + S[3]*np.sin(u)*np.sin(v),
                      S[2] + S[3]*np.cos(v), color=colour, lw=0.3)


def panel_scene(ax):
    S = np.array([0.0, 0.0, 0.0, 2.0])
    L = ag.line_from_points([-4.0, -1.0, -1.5], [4.0, 1.5, 1.0])
    P = ag.plane_from_points([0, 0, 1.2], [1, 0, 1.2], [0, 1, 1.2])
    pts = ag.line_sphere_inter(L, S)
    C = ag.plane_sphere_inter(P, S)              # [x, y, z, r] of circle

    sphere_wire(ax, S)
    t = np.array([0.125, 0.875])                # the part with |x| <= 3
    seg = L[0] + t[:, None]*L[1]
    ax.plot(*seg.T, "b-", lw=1.5, label="line_from_points")
    ax.plot(*pts.T, "ro", ms=6, label="line_sphere_inter")
    a = np.linspace(0, 2*np.pi, 100)
    ax.plot(C[0] + C[3]*np.cos(a), C[1] + C[3]*np.sin(a),
            np.full_like(a, C[2]), "g-", lw=2, label="plane_sphere_inter")
    xx, yy = np.meshgrid([-2.5, 2.5], [-2.5, 2.5])
    ax.plot_surface(xx, yy, np.full_like(xx, 1.2), alpha=0.15, color="g")
    for lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        lim(-3, 3)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("A line and a plane meeting a sphere", fontsize=9)

    EX.check("intersection points lie on the sphere",
             np.allclose(np.linalg.norm(pts - S[:3], axis=1), S[3]))
    EX.check("intersection points lie on the line",
             np.allclose(ag.line_point_dist(L, pts), 0.0, atol=1e-12))
    EX.check("plane z = 1.2 cuts a circle of radius sqrt(4 - 1.44)",
             np.isclose(C[3], np.sqrt(4.0 - 1.44)) and np.isclose(C[2],
                                                                  1.2))
    EX.check("point-plane distance is signed (- below, + above)",
             np.isclose(ag.point_plane_dist([0, 0, 0], P), -1.2)
             and np.isclose(ag.point_plane_dist([0, 0, 3], P), 1.8))


def mc_solid_angle(x1, x2, y1, y2, z, n=400_000):
    """Monte Carlo solid angle of a rectangle in the plane z, from 0."""
    d = RNG.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    up = d[:, 2] > 0
    t = z/d[up, 2]
    x, y = t*d[up, 0], t*d[up, 1]
    hit = (x > x1) & (x < x2) & (y > y1) & (y < y2)
    frac = hit.sum()/n
    return 4*np.pi*frac, 4*np.pi*np.sqrt(frac*(1 - frac)/n)


def panel_solid_angle(ax):
    z_arr = np.geomspace(0.2, 20, 40)
    omega = ag.rect_solid_angle(-1, 1, -1, 1, z_arr)
    ax.loglog(z_arr, omega, "b-", label="rect_solid_angle (exact)")
    ax.loglog(z_arr, 4.0/z_arr**2, "k--", lw=0.8, label="area / z^2")
    ax.axhline(2*np.pi, color="grey", lw=0.6)
    ax.text(0.22, 2*np.pi*1.15, "2 pi (half space)", fontsize=8)

    z_mc = np.array([0.3, 1.0, 3.0, 10.0])
    mc = np.array([mc_solid_angle(-1, 1, -1, 1, z) for z in z_mc])
    ax.errorbar(z_mc, mc[:, 0], yerr=3*mc[:, 1], fmt="ro", ms=4,
                label="Monte Carlo (3 sigma)")
    ax.set_xlabel("distance z")
    ax.set_ylabel("solid angle [sr]")
    ax.legend(fontsize=7)
    ax.set_title("2 x 2 square seen from distance z", fontsize=9)

    exact = ag.rect_solid_angle(-1, 1, -1, 1, z_mc)
    EX.check("rect_solid_angle agrees with Monte Carlo (4 sigma)",
             np.all(np.abs(exact - mc[:, 0]) < 4*mc[:, 1] + 1e-12))
    V = np.array([[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1.0]])
    EX.check("cube face from the centre is 4 pi / 6 (rect and polygon)",
             np.isclose(ag.rect_solid_angle(-1, 1, -1, 1, 1.0), 4*np.pi/6)
             and np.isclose(ag.polygon_solid_angle(V), 4*np.pi/6))
    EX.check("far away, solid angle -> area / z^2",
             np.isclose(omega[-1], 4.0/z_arr[-1]**2, rtol=0.01))
    theta = 0.4
    EX.check("cone_solid_angle = 2 pi (1 - cos theta)",
             np.isclose(ag.cone_solid_angle(theta),
                        2*np.pi*(1 - np.cos(theta))))


def mc_etendue(z, n=400_000):
    """Monte Carlo etendue between two 2 x 2 squares a distance z apart."""
    # Points on A, directions cosine-weighted (Lambertian)
    x, y = RNG.uniform(-1, 1, (2, n))
    r, phi = np.sqrt(RNG.random(n)), 2*np.pi*RNG.random(n)
    dx, dy = r*np.cos(phi), r*np.sin(phi)
    dz = np.sqrt(1 - r**2)
    t = z/dz
    hit = (np.abs(x + t*dx) < 1) & (np.abs(y + t*dy) < 1)
    frac = hit.mean()
    return 4.0*np.pi*frac, 4.0*np.pi*np.sqrt(frac*(1 - frac)/n)


def panel_etendue(ax):
    z_arr = np.geomspace(0.3, 30, 30)
    T = ag.rect_rect_etendue(-1, 1, -1, 1, -1, 1, -1, 1, z_arr)
    ax.loglog(z_arr, T, "b-", label="rect_rect_etendue (exact)")
    ax.loglog(z_arr, 16.0/z_arr**2, "k--", lw=0.8,
              label="A_a A_b / z^2")
    z_mc = np.array([0.5, 2.0, 8.0])
    mc = np.array([mc_etendue(z) for z in z_mc])
    ax.errorbar(z_mc, mc[:, 0], yerr=3*mc[:, 1], fmt="ro", ms=4,
                label="Monte Carlo (3 sigma)")
    ax.set_xlabel("separation z")
    ax.set_ylabel("etendue [length^2 sr]")
    ax.legend(fontsize=7)
    ax.set_title("Two facing 2 x 2 squares", fontsize=9)

    exact = ag.rect_rect_etendue(-1, 1, -1, 1, -1, 1, -1, 1, z_mc)
    EX.check("rect_rect_etendue agrees with Monte Carlo (4 sigma)",
             np.all(np.abs(exact - mc[:, 0]) < 4*mc[:, 1]))
    EX.check("touching squares: etendue -> pi * area",
             np.isclose(ag.rect_rect_etendue(-1, 1, -1, 1, -1, 1, -1, 1,
                                             1e-4), 4*np.pi, rtol=1e-3))


def main():
    fig = plt.figure(figsize=(14, 4.4))
    panel_scene(fig.add_subplot(1, 3, 1, projection="3d"))
    panel_solid_angle(fig.add_subplot(1, 3, 2))
    panel_etendue(fig.add_subplot(1, 3, 3))
    fig.tight_layout()
    EX.save(fig, "analytic_geom.png")
    return EX.finish()


if __name__ == "__main__":
    sys.exit(main())
