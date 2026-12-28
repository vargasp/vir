"""
Example: exact voxelised phantoms from vir.phantoms.

Run from a shell:

    python vir_phantoms.py [OUT_DIR] [--show]

It writes phantoms.png to OUT_DIR (default: ./figures) and checks the
numbers behind it, exiting with status 1 if a check fails.

voxelize_circle and voxelize_sphere fill each pixel with the fraction of
its area (volume) inside the shape, times rho, so edges are grey rather
than jagged and the total is exact. A circle is C = (x, y, r) and a sphere
S = (x, y, z, r) in world units; the grid is centred on the origin, with
pixel (ix, iy) at (censpace(nx, d_pix)[ix], censpace(ny, d_pix)[iy]).
A Phantom holds a table of spheres [x, y, z, r, rho] and voxelises their
sum.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

import vir
import vt
from vir import phantoms
from vir.image.masks import circle_mask
from _example import Example

EX = Example(sys.argv[1:])


def main():
    fig, axs = plt.subplots(1, 4, figsize=(15, 4.0))

    # A circle off the centre: partial-volume edges
    n, d_pix = 32, 0.5
    C = (3.0, -2.0, 4.3)
    img = phantoms.voxelize_circle(C, (n, n), d_pix, rho=2.0)
    ext = (-n*d_pix/2, n*d_pix/2, -n*d_pix/2, n*d_pix/2)
    vt.plot_image(img, ax=axs[0], ticks=True, extent=ext, xtitle="x",
                  ytitle="y", vmin=0, vmax=2)
    a = np.linspace(0, 2*np.pi, 200)
    axs[0].plot(C[0] + C[2]*np.cos(a), C[1] + C[2]*np.sin(a), "r-", lw=0.8)
    axs[0].set_title("voxelize_circle((3, -2, 4.3), (32, 32),\n"
                     "d_pix=0.5, rho=2): grey edges", fontsize=9)

    # Compare with a 0/1 mask of the same circle
    x_arr = vir.censpace(n, d_pix)
    mask = ((x_arr[:, None] - C[0])**2 + (x_arr[None, :] - C[1])**2
            <= C[2]**2)
    area = np.pi*C[2]**2
    axs[1].bar(["exact\n(voxelize)", "0/1 mask"],
               [img.sum()*d_pix**2/2.0, mask.sum()*d_pix**2],
               color=["tab:blue", "tab:grey"])
    axs[1].axhline(area, color="r", lw=1)
    axs[1].text(-0.4, area*1.01, "pi r^2", color="r", fontsize=8)
    axs[1].set_ylim(area*0.9, area*1.06)
    axs[1].set_ylabel("area")
    axs[1].set_title("Total area: partial volume is exact;\n"
                     "a 0/1 mask is not", fontsize=9)

    # A sphere phantom: a Phantom of three spheres
    spheres = [[0.0, 0.0, 0.0, 6.0, 1.0],
               [2.5, 1.0, 1.0, 1.5, 0.5],      # adds to the big sphere
               [-2.0, -2.5, -1.0, 1.0, -0.5]]
    ph = phantoms.Phantom(spheres)
    shape, d_vox = (40, 40, 40), 0.4
    vol = ph.voxelize(shape, d_vox)
    ext3 = (-8, 8, -8, 8)
    vt.plot_image(vol[:, :, 22], ax=axs[2], ticks=True, extent=ext3,
                  xtitle="x", ytitle="y", vmin=0, vmax=1.5, cmap="viridis")
    axs[2].set_title("Phantom(3 spheres).voxelize, slice z = 1\n"
                     "(values add where spheres overlap)", fontsize=9)
    vt.plot_image(vol[:, 20, :], ax=axs[3], ticks=True, extent=ext3,
                  xtitle="x", ytitle="z", vmin=0, vmax=1.5, cmap="viridis")
    axs[3].set_title("slice y = 0.2 (x across, z up)", fontsize=9)
    fig.tight_layout()
    EX.save(fig, "phantoms.png")

    # Checks
    EX.check("circle total = rho * pi r^2 (exact to 1e-4)",
             np.isclose(img.sum()*d_pix**2, 2.0*area, rtol=1e-4))
    EX.check("0/1 mask misses the area by more than partial volume",
             abs(mask.sum()*d_pix**2 - area)
             > abs(img.sum()*d_pix**2/2.0 - area))
    EX.check("circle sits at +x, -y: img[ix, iy] with ix > n/2, iy < n/2",
             img[n - 6, n//2 - 4] == 2.0 and img[5, 5] == 0.0)
    v_exact = sum(4/3*np.pi*s[3]**3*s[4] for s in spheres)
    EX.check("Phantom total = sum of rho * 4/3 pi r^3 (to 0.1%)",
             np.isclose(vol.sum()*d_vox**3, v_exact, rtol=1e-3))
    one = phantoms.voxelize_sphere((0.0, 0.0, 0.0, 6.0), shape, d_vox)
    EX.check("voxelize_spheres = sum of voxelize_sphere",
             np.allclose(phantoms.voxelize_spheres(spheres[:1], shape,
                                                   d_vox), one))
    lo, hi = ph.extent()
    EX.check("extent() is the box around every sphere",
             np.allclose(lo, -6.0) and np.allclose(hi, 6.0))
    EX.check("circle_mask (0/1) is True at the centre of the disc",
             circle_mask((n, n), r=5)[n//2, n//2])
    return EX.finish()


if __name__ == "__main__":
    sys.exit(main())
