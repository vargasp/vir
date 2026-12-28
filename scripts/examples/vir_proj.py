"""
Example: vir.proj's forward projectors against exact sinograms.

Run from a shell:

    python vir_proj.py [OUT_DIR] [--show]

It writes three figures to OUT_DIR (default: ./figures) and checks the
numbers behind them, exiting with status 1 if a check fails. Sizes are
small, so it runs in seconds without numba.

    proj_sinograms.png   a phantom, its exact parallel and fan sinograms,
                         and the ray-driven (rd), separable-footprint (pd)
                         and distance-driven (dd) projections of it
    proj_profiles.png    one view of each, against the exact line
                         integrals, and the error of every method
    proj_cone_view.png   one cone-beam view of two spheres: dd against the
                         exact sinogram, as a detector frame

Sinograms are sino[ia, iu]: view first, then detector bin. vt.plot_image
draws the first axis across, so the figures show the gantry angle across
and u up. Detector bins are centred: u_arr = censpace(nu, du) (plus a
shift su in bins). The analytic sinograms in vir.proj.analytic_sino
average the exact line integral over each bin (n_sub sub-rays), which is
what a projector of a voxelised image should approach.

3-D sinograms are sino[ia, iv, iu], so each view sino[ia] is a detector
frame with rows v and columns u, as a camera stores it. To draw a frame
with u across and v up, pass sino[ia].T to vt.plot_image.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

import vir
import vt
from vir import phantoms
from vir.proj import analytic_sino as asn
from vir.proj import dd, pd, rd
from _example import Example

EX = Example(sys.argv[1:])

N, D_PIX = 64, 1.0
NU, DU = 96, 1.0
NA = 90
DSO, DSD = 150.0, 250.0
CIRCLES = [(6.0, -8.0, 16.0, 1.0),          # x, y, r, rho
           (-14.0, 10.0, 6.0, 0.5),
           (-4.0, -18.0, 3.0, 2.0)]


def phantom_and_exact(ang_arr, u_arr):
    """Return the voxelised phantom and its exact par and fan sinograms."""
    img = sum(phantoms.voxelize_circle(c[:3], (N, N), D_PIX, rho=c[3],
                                       n_quad=32) for c in CIRCLES)
    par = sum(asn.circle_sino_par_2d(c[:3], ang_arr, u_arr, DU, n_sub=8,
                                     rho=c[3]) for c in CIRCLES)
    fan = sum(asn.circle_sino_fan_2d(c[:3], ang_arr, u_arr, DSO, DSD, DU,
                                     n_sub=8, rho=c[3]) for c in CIRCLES)
    return img.astype(np.float32), par, fan


def main():
    ang_arr = np.linspace(0.0, 2*np.pi, NA, endpoint=False)
    u_arr = vir.censpace(NU, DU)
    img, par, fan = phantom_and_exact(ang_arr, u_arr)

    sinos = {
        "par": {"exact": par,
                "rd": rd.rd_fp_par_2d(img, ang_arr, NU, DU),
                "pd": pd.pd_fp_par_2d(img, ang_arr, NU, DU),
                "dd": dd.dd_fp_par_2d(img, ang_arr, NU, DU)},
        "fan": {"exact": fan,
                "rd": rd.rd_fp_fan_2d(img, ang_arr, NU, DSO, DSD, DU),
                "pd": pd.pd_fp_fan_2d(img, ang_arr, NU, DSO, DSD, DU),
                "dd": dd.dd_fp_fan_2d(img, ang_arr, NU, DSO, DSD, DU)},
    }

    # Figure 1: phantom and sinograms
    ext_img = (-N/2, N/2, -N/2, N/2)
    ext_sino = (0.0, 360.0, u_arr[0] - DU/2, u_arr[-1] + DU/2)
    fig, axs = plt.subplots(2, 4, figsize=(15, 7))
    vt.plot_image(img, ax=axs[0, 0], ticks=True, extent=ext_img,
                  xtitle="x", ytitle="y")
    axs[0, 0].set_title("phantom: 3 discs, img[ix, iy]", fontsize=9)
    axs[1, 0].axis("off")
    axs[1, 0].text(0.0, 0.5, f"{NA} views over 360 deg\n{NU} bins, du = "
                   f"{DU:g}\nfan: DSO = {DSO:g}, DSD = {DSD:g}\n\n"
                   "sino[ia, iu]: drawn with\nangle across, u up",
                   fontsize=10, va="center")
    vmax = par.max()
    for row, kind in enumerate(("par", "fan")):
        for col, name in enumerate(("exact", "dd")):
            ax = axs[row, 1 + col]
            vt.plot_image(sinos[kind][name], ax=ax, ticks=True,
                          extent=ext_sino, vmin=0, vmax=vmax,
                          xtitle="angle [deg]", ytitle="u", aspect="auto")
            ax.set_xticks([0, 90, 180, 270, 360])
            ax.set_title(f"{kind}: {name}", fontsize=9)
        diff = sinos[kind]["dd"] - sinos[kind]["exact"]
        lim = np.abs(diff).max()
        vt.plot_image(diff, ax=axs[row, 3], ticks=True, extent=ext_sino,
                      vmin=-lim, vmax=lim, cmap="RdBu_r",
                      xtitle="angle [deg]", ytitle="u", aspect="auto",
                      ctitle="")
        axs[row, 3].set_xticks([0, 90, 180, 270, 360])
        axs[row, 3].set_title(f"{kind}: dd - exact (max {lim:.2f})",
                              fontsize=9)
    fig.tight_layout()
    EX.save(fig, "proj_sinograms.png")

    # Figure 2: one view, and the error of every method
    ia = 10                                  # 40 degrees
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    errs = {}
    for ax, kind in zip(axs[:2], ("par", "fan")):
        ax.plot(u_arr, sinos[kind]["exact"][ia], "k-", lw=2.5,
                label="exact (analytic_sino)")
        for name, style in (("rd", "--"), ("pd", ":"), ("dd", "-.")):
            ax.plot(u_arr, sinos[kind][name][ia], style, lw=1.3,
                    label=name)
            errs[kind, name] = (np.sqrt(np.mean((sinos[kind][name]
                                                 - sinos[kind]["exact"])**2))
                                / sinos[kind]["exact"].max())
        ax.set_xlabel("u")
        ax.set_ylabel("line integral")
        ax.legend(fontsize=8)
        ax.set_title(f"{kind}-beam, view {ia} "
                     f"({np.degrees(ang_arr[ia]):.0f} deg)", fontsize=9)
    names = ["rd", "pd", "dd"]
    x = np.arange(3)
    axs[2].bar(x - 0.2, [100*errs["par", n] for n in names], 0.4,
               label="parallel")
    axs[2].bar(x + 0.2, [100*errs["fan", n] for n in names], 0.4,
               label="fan")
    axs[2].set_xticks(x, names)
    axs[2].set_ylabel("RMS error [% of max]")
    axs[2].legend(fontsize=8)
    axs[2].set_title("Error against the exact sinogram", fontsize=9)
    fig.tight_layout()
    EX.save(fig, "proj_profiles.png")

    # Checks
    for (kind, name), e in errs.items():
        EX.check(f"{kind} {name}: RMS error under 2% of the maximum",
                 e < 0.02)
    EX.check("sinogram layout is (na, nu)",
             sinos["par"]["dd"].shape == (NA, NU))
    total = img.sum()*D_PIX**2
    EX.check("parallel: every view integrates to the phantom's total",
             np.allclose(sinos["par"]["dd"].sum(axis=1)*DU, total,
                         rtol=1e-3))
    EX.check("parallel views 180 deg apart are mirror images in u",
             np.allclose(sinos["par"]["exact"][0],
                         sinos["par"]["exact"][NA//2][::-1], atol=1e-6))
    # +x disc: at ang = 0 the rays run along +x, so x does not move u;
    # at ang = 90 deg, u = -x: the big disc (x = 6) is at u = -6
    peak_u = u_arr[np.argmax(asn.circle_sino_par_2d(
        CIRCLES[0][:3], [np.pi/2], u_arr, DU)[0])]
    EX.check("u along (-sin, cos): at 90 deg, the disc at x = 6 is at "
             "u = -6", abs(peak_u + 6.0) <= DU)
    rng = np.random.default_rng(0)
    y = rng.random((NA, NU)).astype(np.float32)
    for name, fp, bp in (
            ("rd", lambda v: rd.rd_fp_par_2d(v, ang_arr, NU, DU),
             lambda s: rd.rd_bp_par_2d(s, ang_arr, (N, N), DU, norm=False)),
            ("dd", lambda v: dd.dd_fp_par_2d(v, ang_arr, NU, DU),
             lambda s: dd.dd_bp_par_2d(s, ang_arr, (N, N), DU,
                                       norm=False))):
        lhs = float(np.sum(fp(img).astype(float)*y))
        rhs = float(np.sum(img.astype(float)*bp(y)))
        EX.check(f"{name}: back projection (norm=False) is the adjoint, "
                 "<Ax, y> = <x, A^T y>", abs(lhs - rhs) < 1e-4*abs(lhs))
    cone_view()
    return EX.finish()


def cone_view():
    """One cone-beam view as a detector frame, dd against exact."""
    spheres = [(0.0, 8.0, 6.0, 4.0),             # x, y, z, r (rho 1)
               (-3.0, -7.0, -5.0, 2.5)]
    shape, nu, nv = (32, 32, 24), 48, 32
    u_arr, v_arr = vir.censpace(nu), vir.censpace(nv)
    vol = sum(phantoms.voxelize_sphere(S, shape) for S in spheres)
    view = dd.dd_fp_cone_3d(vol, [0.0], nu, nv, DSO, DSD)[0]    # (nv, nu)
    exact = sum(asn.sphere_sino_cone_3d(S, [0.0], u_arr, v_arr, DSO, DSD,
                                        n_sub=4)[0] for S in spheres)

    ext = (u_arr[0] - 0.5, u_arr[-1] + 0.5, v_arr[0] - 0.5, v_arr[-1] + 0.5)
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    lim = np.abs(view - exact).max()
    for ax, data, title, kw in (
            (axs[0], view, "dd_fp_cone_3d(...)[0], shape (nv, nu)", {}),
            (axs[1], exact, "sphere_sino_cone_3d (exact)", {}),
            (axs[2], view - exact, f"dd - exact (max {lim:.2f}): the "
             "voxel staircase\nof the coarse spheres at their edges",
             dict(cmap="RdBu_r", vmin=-lim, vmax=lim))):
        vt.plot_image(data.T, ax=ax, ticks=True, extent=ext, xtitle="u",
                      ytitle="v", ctitle="line integral", **kw)
        ax.set_title(title, fontsize=9)
    mag = DSD/DSO
    axs[0].plot(mag*8.0, mag*6.0, "w+", ms=10)
    fig.suptitle("Cone beam at ang = 0: u is +y and v is +z, magnified "
                 "by DSD/DSO; drawn with plot_image(view.T)", fontsize=10)
    fig.tight_layout()
    EX.save(fig, "proj_cone_view.png")

    EX.check("cone view is a detector frame (nv, nu)", view.shape == (nv, nu))
    iv, iu = np.unravel_index(np.argmax(exact), exact.shape)
    EX.check("the sphere at y = 8, z = 6 peaks at u = 8*DSD/DSO, "
             "v = 6*DSD/DSO (to a bin)",
             abs(u_arr[iu] - mag*8.0) <= 1 and abs(v_arr[iv] - mag*6.0) <= 1)
    EX.check("dd cone view: frame total within 1.5% of the exact one",
             abs(view.sum()/exact.sum() - 1) < 0.015)
    EX.check("dd cone view: RMS error under 3% of the maximum",
             np.sqrt(np.mean((view - exact)**2)) < 0.03*exact.max())


if __name__ == "__main__":
    sys.exit(main())
