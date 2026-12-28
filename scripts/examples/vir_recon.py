"""
Example: reconstruction with vir.recon (filters, FBP and SIRT).

Run from a shell:

    python vir_recon.py [OUT_DIR] [--show]

It writes two figures to OUT_DIR (default: ./figures) and checks the
numbers behind them, exiting with status 1 if a check fails. Sizes are
small, so it runs in about half a minute without numba.

    recon_fbp.png    the ramp filter and its windows; parallel and fan FBP
                     of a phantom from exact sinograms, and a profile
    recon_sirt.png   SIRT with ray-driven projectors: the image after a few
                     and many iterations, and the residual per iteration

FBP takes a sinogram sino[ia, iu] and the scan geometry and returns
img[ix, iy] on a centred grid of pixel size d_pix. SIRT takes any forward
projector fp(img) -> sino and its back projector bp(sino) -> img, so the
same function reconstructs any geometry vir.proj supports.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

import vir
import vt
from vir import phantoms
from vir.proj import analytic_sino as asn
from vir.proj import rd
from vir.recon import fbp, filtration, sirt
from _example import Example

EX = Example(sys.argv[1:])

N, NU, DU = 64, 96, 1.0
DSO, DSD = 150.0, 250.0
DU_FAN = 1.5                 # fan bins: field of view radius 41.5
CIRCLES = [(0.0, 0.0, 26.0, 1.0),           # x, y, r, rho
           (8.0, -6.0, 7.0, 0.5),            # adds to the big disc
           (-12.0, 9.0, 4.0, -0.5)]


def phantom():
    img = sum(phantoms.voxelize_circle(c[:3], (N, N), rho=c[3], n_quad=32)
              for c in CIRCLES)
    return img.astype(np.float32)


def exact_sino(kind, ang_arr, u_arr, du):
    if kind == "par":
        return sum(asn.circle_sino_par_2d(c[:3], ang_arr, u_arr, du,
                                          n_sub=8, rho=c[3])
                   for c in CIRCLES)
    return sum(asn.circle_sino_fan_2d(c[:3], ang_arr, u_arr, DSO, DSD, du,
                                      n_sub=8, rho=c[3]) for c in CIRCLES)


def figure_fbp(img):
    ang_par = np.linspace(0.0, np.pi, 180, endpoint=False)
    ang_fan = np.linspace(0.0, 2*np.pi, 360, endpoint=False)
    sino_par = exact_sino("par", ang_par, vir.censpace(NU, DU), DU)
    u_fan = vir.censpace(NU, DU_FAN)
    sino_fan = exact_sino("fan", ang_fan, u_fan, DU_FAN)
    rec_par = fbp.fbp_par_2d(sino_par, ang_par, (N, N), DU)
    rec_fan = fbp.fbp_fan_2d(sino_fan, ang_fan, (N, N), DSO, DSD, DU_FAN)
    # Field of view: the circle every view's fan covers
    r_fov = DSO*np.sin(np.arctan((u_fan[-1] + DU_FAN/2)/DSD))
    rec_hann = fbp.fbp_par_2d(sino_par, ang_par, (N, N), DU,
                              filter_type="hann")

    fig, axs = plt.subplots(1, 5, figsize=(18, 3.8))
    H, freq = filtration.ramp_filter(NU, DU, return_freq=True)  # du = 1
    H_ideal = filtration.ramp_filter(NU, DU, real_space=False)
    axs[0].plot(freq, H_ideal, "k:", label="|f| (real_space=False)")
    axs[0].plot(freq, H, "k-", label="ramp (band-limited)")
    for name in ("shepp-logan", "hann", "gaussian"):
        axs[0].plot(freq, filtration.window_filter(H, freq, DU,
                                                   filter_type=name),
                    label=name)
    axs[0].set_xlabel("frequency [cycles/length]")
    axs[0].set_ylabel("H(f)")
    axs[0].legend(fontsize=7)
    axs[0].set_title("ramp_filter and window_filter", fontsize=9)

    ext = (-N/2, N/2, -N/2, N/2)
    for ax, rec, title in ((axs[1], img, "phantom"),
                           (axs[2], rec_par, "fbp_par_2d (180 views)"),
                           (axs[3], rec_fan, "fbp_fan_2d (360 views)\n"
                            "dashed: field of view")):
        vt.plot_image(rec, ax=ax, ticks=True, extent=ext, vmin=0.0,
                      vmax=1.6, xtitle="x", ytitle="y")
        ax.set_title(title, fontsize=9)
    a = np.linspace(0, 2*np.pi, 200)
    axs[3].plot(r_fov*np.cos(a), r_fov*np.sin(a), "--", color="tab:orange",
                lw=1)
    x_arr = vir.censpace(N)
    iy = N//2 - 6                         # y = -5.5, through the small disc
    axs[4].plot(x_arr, img[:, iy], "k-", lw=2, label="phantom")
    axs[4].plot(x_arr, rec_par[:, iy], "--", label="par, ramp")
    axs[4].plot(x_arr, rec_hann[:, iy], ":", label="par, hann")
    axs[4].plot(x_arr, rec_fan[:, iy], "-.", label="fan, ramp")
    axs[4].set_xlabel("x")
    axs[4].legend(fontsize=7)
    axs[4].set_title(f"profile img[:, {iy}] (y = {x_arr[iy]:g})",
                     fontsize=9)
    fig.tight_layout()
    EX.save(fig, "recon_fbp.png")

    inner = phantoms.voxelize_circle((0, 0, 20.0), (N, N)) == 1.0
    flat = inner & (img == 1.0)
    x2 = vir.censpace(N)[:, None]**2 + vir.censpace(N)[None, :]**2
    gap = (x2 > 28.0**2) & (x2 < r_fov**2)     # outside the disc, in FOV
    EX.check("FBP fan: background inside the field of view is 0 (0.01)",
             abs(rec_fan[gap].mean()) < 0.01)
    for name, rec in (("par", rec_par), ("fan", rec_fan)):
        EX.check(f"FBP {name}: flat region is 1 to within 2% (mean)",
                 abs(rec[flat].mean() - 1.0) < 0.02)
        EX.check(f"FBP {name}: mean error inside the disc under 0.05",
                 np.abs(rec - img)[inner].mean() < 0.05)
    EX.check("FBP: small disc (+x, -y) is at img[ix > N/2, iy < N/2]",
             rec_par[N//2 + 8, N//2 - 6] > 1.3)
    EX.check("hann window smooths edges (smaller largest step)",
             np.abs(np.diff(rec_hann[:, iy])).max()
             < np.abs(np.diff(rec_par[:, iy])).max())
    EX.check("ideal ramp is |f|", np.allclose(H_ideal, np.abs(freq)))
    EX.check("band-limited ramp is not 0 at f = 0 (no DC loss)",
             H[0] > 0)


def figure_sirt(img):
    n_iter = 30
    ang = np.linspace(0.0, np.pi, 40, endpoint=False)
    sino = rd.rd_fp_par_2d(img, ang, NU, DU)

    def fp(x):
        return rd.rd_fp_par_2d(x, ang, NU, DU)

    def bp(s):
        return rd.rd_bp_par_2d(s, ang, (N, N), DU)

    resid, err, snaps = [], [], {}

    def record(k, x):
        resid.append(np.linalg.norm(fp(x) - sino)/np.linalg.norm(sino))
        err.append(np.abs(x - img).mean())
        if k in (3, n_iter):
            snaps[k] = x.copy()

    sirt.sirt(sino, fp, bp, (N, N), n_iter=n_iter, callback=record)

    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    ext = (-N/2, N/2, -N/2, N/2)
    for ax, k in zip(axs[:2], (3, n_iter)):
        vt.plot_image(snaps[k], ax=ax, ticks=True, extent=ext, vmin=0.0,
                      vmax=1.6, xtitle="x", ytitle="y")
        ax.set_title(f"sirt(..., n_iter={k}), rd projectors, 40 views",
                     fontsize=9)
    its = np.arange(1, n_iter + 1)
    axs[2].semilogy(its, resid, label="|fp(x) - sino| / |sino|")
    axs[2].semilogy(its, err, label="mean |x - phantom|")
    axs[2].set_xlabel("iteration")
    axs[2].legend(fontsize=8)
    axs[2].set_title("SIRT convergence (callback(k, img))", fontsize=9)
    fig.tight_layout()
    EX.save(fig, "recon_sirt.png")

    EX.check("SIRT residual falls every iteration",
             np.all(np.diff(resid) < 0))
    EX.check(f"SIRT residual below 5% after {n_iter} iterations",
             resid[-1] < 0.05)
    EX.check(f"SIRT error falls from iteration 3 to {n_iter}",
             err[-1] < err[2])


if __name__ == "__main__":
    img = phantom()
    figure_fbp(img)
    figure_sirt(img)
    sys.exit(EX.finish())
