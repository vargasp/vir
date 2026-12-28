"""
Example: vir's core helpers and coordinate conversions, drawn as figures.

Run from a shell:

    python vir_core.py [OUT_DIR] [--show]

It writes two figures to OUT_DIR (default: ./figures) and checks the
numbers behind them, exiting with status 1 if a check fails.

    core_grid.png     pixel centres (censpace) and edges (boundspace) of a
                      grid, how img[ix, iy] is drawn, and rebin
    core_coords.png   polar and spherical coordinates, points on a circle
                      and a sphere, and a 2-D polynomial fit

Grids in vir are centred: censpace(n, d, c) gives n centres spaced d apart
around c, and boundspace the n + 1 edges between and around them. An image
img[ix, iy] has pixel (ix, iy) at (x_arr[ix], y_arr[iy]), and vt.plot_image
draws x across and y up with extent set from the edges.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

import vir
import vt
from vir import coords
from _example import Example

EX = Example(sys.argv[1:])


def figure_grid():
    nx, ny, d_pix = 6, 4, 2.0
    x_arr, y_arr = vir.censpace(nx, d_pix), vir.censpace(ny, d_pix, c=1.0)
    x_bnd, y_bnd = vir.boundspace(nx, d_pix), vir.boundspace(ny, d_pix,
                                                             c=1.0)
    # An image whose value encodes its index: img[ix, iy] = 10*ix + iy
    img = 10.0*np.arange(nx)[:, None] + np.arange(ny)[None, :]

    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    ax = axs[0]
    vt.plot_image(img, ax=ax, cmap="viridis", ticks=True,
                  extent=(x_bnd[0], x_bnd[-1], y_bnd[0], y_bnd[-1]),
                  xtitle="x", ytitle="y")
    for ix in range(nx):
        for iy in range(ny):
            ax.text(x_arr[ix], y_arr[iy], f"[{ix},{iy}]", ha="center",
                    va="center", fontsize=7, color="w")
    ax.plot(*np.meshgrid(x_arr, y_arr), "r.", ms=3)
    ax.set_xticks(x_bnd)
    ax.set_yticks(y_bnd)
    ax.grid(color="w", lw=0.5)
    ax.set_title("img[ix, iy] = 10 ix + iy, d_pix = 2\ncentres (red) from "
                 "censpace, edges (grid) from boundspace", fontsize=9)

    # 1-D view of centres and edges
    ax = axs[1]
    ax.plot(x_bnd, np.zeros_like(x_bnd), "k|", ms=20, label="boundspace")
    ax.plot(x_arr, np.zeros_like(x_arr), "ro", label="censpace")
    for n, c, yy in ((5, 0.0, 1.0), (4, 0.0, 2.0), (4, 1.0, 3.0)):
        ax.plot(vir.boundspace(n, 1.0, c), np.full(n + 1, yy), "k|", ms=12)
        ax.plot(vir.censpace(n, 1.0, c), np.full(n, yy), "ro", ms=4)
        ax.text(5.5, yy, f"n={n}, d=1, c={c:g}", va="center", fontsize=8)
    ax.text(5.5, 0.0, f"n={nx}, d=2, c=0", va="center", fontsize=8)
    ax.axvline(0.0, color="grey", lw=0.5)
    ax.set_xlim(-7, 9)
    ax.set_ylim(-1, 4)
    ax.set_yticks([])
    ax.set_xlabel("position")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("centres sit midway between edges;\n"
                 "even n has no sample at c", fontsize=9)

    # rebin averages blocks
    fine = vir.phantoms.voxelize_circle((0.0, 0.0, 9.0), (32, 32))
    coarse = vir.rebin(fine, (8, 8))
    vt.plot_image(coarse, ax=axs[2], ticks=True, vmin=0, vmax=1,
                  extent=(-16, 16, -16, 16), xtitle="x", ytitle="y")
    axs[2].contour(vir.censpace(32), vir.censpace(32), fine.T, [0.5],
                   colors="tab:orange")
    axs[2].set_title("rebin(32 x 32 disc, (8, 8)): block means\n"
                     "(orange: the fine image's edge)", fontsize=9)
    fig.tight_layout()
    EX.save(fig, "core_grid.png")

    EX.check("censpace is centred on c",
             np.isclose(y_arr.mean(), 1.0) and np.isclose(x_arr.mean(), 0))
    EX.check("centres are the midpoints of the edges",
             np.allclose((x_bnd[1:] + x_bnd[:-1])/2, x_arr))
    EX.check("edges span n*d", np.isclose(x_bnd[-1] - x_bnd[0], nx*d_pix))
    EX.check("odd n has a centre at c, even n does not",
             0.0 in vir.censpace(5) and 0.0 not in vir.censpace(4))
    EX.check("rebin keeps the mean", np.isclose(coarse.mean(), fine.mean()))
    EX.check("rebin averages 4 x 4 blocks",
             np.isclose(coarse[3, 3], fine[12:16, 12:16].mean()))


def figure_coords():
    fig = plt.figure(figsize=(13, 4.2))

    # Polar: radius and azimuth from +x, counterclockwise
    ax = fig.add_subplot(1, 3, 1)
    pts = np.asarray(vir.sample_circle(2.0, 12))     # (2, n): x, y
    ax.plot(*np.c_[pts, pts[:, :1]], "o-", ms=4)      # closed
    for k in (0, 3, 5):
        r, az = coords.cart_to_pol(*pts[:, k])
        ax.annotate(f"az = {np.degrees(az):.0f} deg", pts[:, k],
                    xytext=(5, 5), textcoords="offset points", fontsize=8)
    x, y = coords.pol_to_cart(2.0, np.pi/3)
    ax.plot([0, x], [0, y], "r-")
    ax.plot([0, 2.6], [0, 0], "k-", lw=0.6)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("sample_circle(2, 12); cart_to_pol gives (r, az),\n"
                 "az from +x counterclockwise (red: pol_to_cart(2, pi/3))",
                 fontsize=9)

    # Spherical: azimuth from +x, elevation from the xy plane
    ax = fig.add_subplot(1, 3, 2, projection="3d")
    pts = np.asarray(vir.sample_sphere(1.0, 400))    # (3, n): x, y, z
    r, az, el = coords.cart_to_sph(*pts)
    sc = ax.scatter(*pts, c=np.degrees(el), s=6, cmap="coolwarm")
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    fig.colorbar(sc, ax=ax, shrink=0.6, label="elevation [deg]")
    ax.set_title("sample_sphere(1, 400), coloured by\n"
                 "elevation from cart_to_sph", fontsize=9)

    # polyfit2d on an [ix, iy] grid
    ax = fig.add_subplot(1, 3, 3)
    x = np.linspace(-1, 1, 21)
    y = np.linspace(-1, 1.5, 26)
    X, Y = np.meshgrid(x, y, indexing="ij")
    rng = np.random.default_rng(1)
    z_true = 1.0 + 2.0*X - 3.0*Y**2 + 0.5*X*Y
    z = z_true + rng.normal(0.0, 0.05, X.shape)
    coef = vir.polyfit2d(x, y, z, 2, 2)[0].reshape(3, 3)
    z_fit = np.polynomial.polynomial.polygrid2d(x, y, coef)
    vt.plot_image(z_fit, ax=ax, cmap="viridis", ticks=True,
                  extent=(x[0], x[-1], y[0], y[-1]), xtitle="x",
                  ytitle="y")
    ax.set_title("polyfit2d(x, y, z[ix, iy], 2, 2): fit of\n"
                 "1 + 2x - 3y^2 + 0.5xy plus noise", fontsize=9)
    fig.tight_layout()
    EX.save(fig, "core_coords.png")

    r, az = coords.cart_to_pol(0.0, 3.0)
    EX.check("cart_to_pol: +y is az = pi/2", np.isclose(az, np.pi/2)
             and np.isclose(r, 3.0))
    xyz = np.array([0.3, -0.4, 0.5])
    EX.check("spherical round trip",
             np.allclose(coords.sph_to_cart(*coords.cart_to_sph(*xyz)),
                         xyz))
    EX.check("sample_sphere points lie on the sphere",
             np.allclose(np.linalg.norm(pts, axis=0), 1.0))
    EX.check("sample_sphere covers both hemispheres evenly",
             abs(pts[2].mean()) < 0.01)
    EX.check("polyfit2d: coef[i, j] multiplies x^i y^j",
             np.allclose([coef[0, 0], coef[1, 0], coef[0, 2], coef[1, 1]],
                         [1.0, 2.0, -3.0, 0.5], atol=0.05))
    EX.check("polyfit2d surface within the noise",
             np.abs(z_fit - z_true).max() < 0.05)


if __name__ == "__main__":
    figure_grid()
    figure_coords()
    sys.exit(EX.finish())
