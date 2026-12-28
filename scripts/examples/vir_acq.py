"""
Example: the scan geometry in vir.acq (and so in vir.proj), drawn.

Run from a shell:

    python vir_acq.py [OUT_DIR] [--show]

It writes acq_geometry.png to OUT_DIR (default: ./figures) and checks the
numbers behind it, exiting with status 1 if a check fails.

The gantry (shared by vir.acq and every vir.proj projector)
-----------------------------------------------------------
At gantry angle ang the source sits at DSO*(cos ang, sin ang) and the
detector centre opposite it, at -(DSD - DSO)*(cos ang, sin ang). The
detector axis u points along (-sin ang, cos ang), and v along z. Parallel
rays travel along (cos ang, sin ang); a line integral does not depend on
the direction, so parallel and fan sinograms agree where they should, with
u the same in both. A helical scan moves the source along
z by pitch*collimation per rotation; Scan.z_arr holds the z of each view.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

from vir.acq import Detector, Grid, Scan, ray_ends_circular, ray_ends_square
from _example import Example

EX = Example(sys.argv[1:])
ANG = np.radians(30.0)


def draw_grid(ax, grid):
    """Outline an image grid and mark its centre."""
    x0, x1 = grid.x_bnd_arr[[0, -1]]
    y0, y1 = grid.y_bnd_arr[[0, -1]]
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                               ec="k", lw=1))
    ax.plot(0, 0, "k+", ms=8)


def draw_u_axis(ax, centre, ang, length):
    """Draw the detector u axis, (-sin ang, cos ang), beside the detector."""
    u_hat = np.array([-np.sin(ang), np.cos(ang)])
    start = centre - 4.0*np.array([np.cos(ang), np.sin(ang)])  # behind it
    ax.annotate("", xy=start + length*u_hat, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color="tab:purple", lw=2))
    ax.text(*(start + length*u_hat - 4.0*np.array([np.cos(ang),
                                                   np.sin(ang)])),
            "+u", color="tab:purple", fontsize=10, ha="center",
            va="center", weight="bold")


def panel_par(ax, grid, det):
    pt_src, pt_trg = ray_ends_circular(det.u_arr, [ANG], "par")
    scale = 40.0/np.linalg.norm(pt_src[0, 0, :2] - pt_trg[0, 0, :2])
    mid = (pt_src + pt_trg)/2.0
    # Shorten the (very long) rays to the plot
    a = mid + (pt_src - mid)*scale
    b = mid + (pt_trg - mid)*scale
    for k in range(det.nu):
        ax.annotate("", xy=b[0, k, :2], xytext=a[0, k, :2],
                    arrowprops=dict(arrowstyle="->", color="tab:blue",
                                    lw=0.8))
    draw_grid(ax, grid)
    det_c = (b[0, det.nu//2, :2] + b[0, det.nu//2 - 1, :2])/2.0
    ax.plot(b[0, :, 0], b[0, :, 1], "-", color="tab:green", lw=4)
    draw_u_axis(ax, det_c, ANG, 8.0)
    ax.annotate("ang", xy=(14*np.cos(ANG/2), 14*np.sin(ANG/2)), fontsize=9)
    ax.plot([0, 18], [0, 0], "k:", lw=0.8)
    ax.plot([0, 18*np.cos(ANG)], [0, 18*np.sin(ANG)], "k:", lw=0.8)
    ax.set_title("kind='par', ang = 30 deg:\nrays along (cos, sin); "
                 "u along (-sin, cos)", fontsize=9)
    return pt_src, pt_trg


def panel_fan(ax, grid, det, DSO, DSD):
    pt_src, pt_trg = ray_ends_circular(det.u_arr, [ANG], "fan", DSO=DSO,
                                       DSD=DSD)
    for k in range(det.nu):
        ax.plot([pt_src[0, k, 0], pt_trg[0, k, 0]],
                [pt_src[0, k, 1], pt_trg[0, k, 1]], "-", color="tab:blue",
                lw=0.7)
    draw_grid(ax, grid)
    src = DSO*np.array([np.cos(ANG), np.sin(ANG)])
    det_c = -(DSD - DSO)*np.array([np.cos(ANG), np.sin(ANG)])
    ax.plot(*src, "o", color="tab:red", ms=8)
    ax.text(src[0] - 18, src[1] + 4, "source at DSO (cos, sin)",
            fontsize=8, color="tab:red")
    ax.plot(pt_trg[0, :, 0], pt_trg[0, :, 1], "-", color="tab:green", lw=4)
    ax.text(-34, -40, "detector centre at\n-(DSD - DSO) (cos, sin)",
            fontsize=8, color="tab:green")
    draw_u_axis(ax, det_c, ANG, 8.0)
    ax.set_title(f"kind='fan', DSO = {DSO:g}, DSD = {DSD:g}", fontsize=9)
    return pt_src, pt_trg


def panel_helical(ax):
    nv, collimation = 8, 8.0
    for pitch, col in ((0.5, "tab:blue"), (1.0, "tab:orange"),
                       (1.5, "tab:green")):
        scan = Scan(na=72, coverage=6*np.pi, pitch=pitch,
                    collimation=collimation)
        ax.plot(np.degrees(scan.ang_arr), scan.z_arr, ".", color=col,
                ms=3, label=f"pitch {pitch:g}")
        # rows covered by the first view of each rotation
        for ia in range(0, scan.na, int(scan.na_rot)):
            ax.plot([np.degrees(scan.ang_arr[ia])]*2,
                    scan.z_arr[ia] + np.array([-1, 1])*collimation/2,
                    "-", color=col, lw=0.8, alpha=0.5)
    ax.set_xlabel("gantry angle [deg]")
    ax.set_ylabel("source z")
    ax.set_xticks([0, 360, 720, 1080])
    ax.legend(fontsize=8)
    ax.set_title(f"Scan(na=72, coverage=6 pi, pitch, collimation={nv})\n"
                 "z_arr per view; bars: detector z extent", fontsize=9)


def panel_square(ax):
    dist = 20.0
    u_arr = np.linspace(-12, 12, 7)
    pt_src, pt_trg = ray_ends_square(u_arr, dist, [np.radians(70.0)],
                                     reach=2.2)
    colours = ("tab:blue", "tab:orange", "tab:green", "tab:red")
    for side, col in enumerate(colours):
        for k in range(u_arr.size):
            ax.annotate("", xy=pt_trg[k, 0, side, :2],
                        xytext=pt_src[k, 0, side, :2],
                        arrowprops=dict(arrowstyle="->", color=col,
                                        lw=0.7))
        ax.plot(pt_src[:, 0, side, 0], pt_src[:, 0, side, 1], "-",
                color=col, lw=4, label=f"side {side}")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_title("ray_ends_square: four detector sides,\nrays at 70 deg "
                 "from each side's x axis", fontsize=9)
    return pt_src, pt_trg


def main():
    grid = Grid((32, 32), d=1.0, ndim=2)
    det = Detector(nu=8, du=4.0)
    DSO, DSD = 45.0, 75.0

    fig, axs = plt.subplots(1, 4, figsize=(16, 4.4))
    p_src, p_trg = panel_par(axs[0], grid, det)
    f_src, f_trg = panel_fan(axs[1], grid, det, DSO, DSD)
    panel_helical(axs[2])
    s_src, s_trg = panel_square(axs[3])
    for ax in axs[[0, 1, 3]]:
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    axs[0].set_xlim(-30, 30)
    axs[0].set_ylim(-30, 30)
    axs[1].set_xlim(-40, 50)
    axs[1].set_ylim(-45, 45)
    fig.tight_layout()
    EX.save(fig, "acq_geometry.png")

    # Checks: the figure's geometry, in numbers
    c, s = np.cos(ANG), np.sin(ANG)
    r = p_trg[0] - p_src[0]
    EX.check("parallel rays travel along (cos, sin)",
             np.allclose(r[:, :2]/np.linalg.norm(r, axis=1)[:, None],
                         [c, s]))
    off = p_src[0, :, :2] @ np.array([-s, c])
    EX.check("parallel ray k sits at u = u_arr[k] along (-sin, cos)",
             np.allclose(off, det.u_arr))
    EX.check("fan source at DSO*(cos, sin)",
             np.allclose(f_src[0, :, :2], DSO*np.array([c, s])))
    det_pts = f_trg[0, :, :2] + (DSD - DSO)*np.array([c, s])
    EX.check("fan detector bins at -(DSD - DSO)(cos, sin) + u(-sin, cos)",
             np.allclose(det_pts, det.u_arr[:, None]*[-s, c]))
    scan = Scan(na=72, coverage=6*np.pi, pitch=1.0, collimation=8.0)
    EX.check("helical: z advances pitch*collimation per rotation",
             np.isclose(scan.z_arr[int(scan.na_rot)] - scan.z_arr[0], 8.0))
    EX.check("helical: z_arr is centred on 0",
             np.isclose(scan.z_arr.mean(), 0.0))
    EX.check("square: side 0 lies at y = -dist",
             np.allclose(s_src[:, 0, 0, 1], -20.0))
    EX.check("square: side 1 is side 0 reflected about y = x",
             np.allclose(s_src[:, 0, 1, :2], s_src[:, 0, 0, 1::-1]))
    EX.check("grid edges span the image",
             np.isclose(grid.x_bnd_arr[-1] - grid.x_bnd_arr[0], 32.0))
    return EX.finish()


if __name__ == "__main__":
    sys.exit(main())
