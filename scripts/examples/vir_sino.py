"""
Example: sinogram tools in vir.sino (rotation, calibration, helical).

Run from a shell:

    python vir_sino.py [OUT_DIR] [--show]

It writes sino.png to OUT_DIR (default: ./figures) and checks the numbers
behind it, exiting with status 1 if a check fails.

    top row       rotation: an off-centre object traces a sine in the
                  sinogram's centre of gravity (cog). Per-view jitter of
                  the rotation axis shows up as departures from that sine;
                  correct_rotation_axis measures and removes them.
    bottom left   calibration: the mismatch between conjugate views of a
                  helical scan is smallest at the true axis offset;
                  calib_grid_search finds it
    bottom right  helical: an axial sinogram resampled onto a helix
                  (axial_to_helical), and slices recovered from the helix
                  (helical_to_axial)

Sinograms are sino[ia, iu] or sino[ia, iu, iv] (view, detector bin, row).
vt.plot_image draws the first axis across, so views run left to right.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

import vir
import vt
from vir.acq import Scan
from vir.proj import analytic_sino as asn
from vir.sino import calibration as cal
from vir.sino import helical as hel
from vir.sino import rotation as rot
from _example import Example

EX = Example(sys.argv[1:])
RNG = np.random.default_rng(4)


def rotation_panels(axs):
    ang = np.linspace(0, 2*np.pi, 120, endpoint=False)
    nu, du, nv = 81, 0.5, 4
    u_arr = vir.censpace(nu, du)
    one = asn.circle_sino_par_2d((3.0, -4.0, 1.5), ang, u_arr, du, n_sub=4)
    sino = np.repeat(one[:, None, :], nv, axis=1)          # (na, nv, nu)

    jitter = RNG.uniform(-1.5, 1.5, ang.size)              # [bins]
    jitter -= jitter.mean()
    shaken = rot.shift_sino(sino, jitter)
    fixed, err = rot.correct_rotation_axis(shaken, ang)

    ext = (0, 360, u_arr[0] - du/2, u_arr[-1] + du/2)
    vt.plot_image(shaken[:, 0, :], ax=axs[0], ticks=True, extent=ext,
                  aspect="auto", xtitle="angle [deg]", ytitle="u")
    axs[0].set_title("sino[ia, iu] with per-view axis jitter", fontsize=9)

    deg = np.degrees(ang)
    cog_shaken = rot.center_of_gravity(shaken)[:, 0]
    offset, amp, phase, _ = rot.fit_cog_sine(fixed[:, 0, :], ang)
    axs[1].plot(deg, cog_shaken, ".", ms=3, label="cog, jittered")
    axs[1].plot(deg, rot.center_of_gravity(fixed)[:, 0], ".", ms=3,
                label="cog, corrected")
    axs[1].plot(deg, rot.cog_sine(ang, offset, amp, phase), "k-", lw=1,
                label="cog_sine fit")
    axs[1].set_xlabel("angle [deg]")
    axs[1].set_ylabel("centre of gravity [bin]")
    axs[1].legend(fontsize=7)
    axs[1].set_title("cog = offset + amplitude cos(ang + phase)",
                     fontsize=9)

    vt.plot_image(fixed[:, 0, :], ax=axs[2], ticks=True, extent=ext,
                  aspect="auto", xtitle="angle [deg]", ytitle="u")
    axs[2].set_title("correct_rotation_axis(sino, ang)", fontsize=9)

    # A sine fit cannot see the part of the jitter that is itself a sine
    basis = np.stack([np.ones_like(ang), np.cos(ang), np.sin(ang)], 1)
    seen = jitter - basis @ np.linalg.lstsq(basis, jitter, rcond=None)[0]
    EX.check("correct_rotation_axis finds the jitter (all but its sine "
             "part) to 0.03 bins", np.allclose(err, -seen, atol=0.03))
    cog = rot.center_of_gravity(fixed)[:, 0]
    EX.check("after correction the cog follows a sine to 0.05 bins",
             np.abs(cog - rot.cog_sine(ang, offset, amp, phase)).max()
             < 0.05)
    # (on the clean sinogram: the jitter's own sine part moves the fit)
    amp_clean = rot.fit_cog_sine(sino[:, 0, :], ang)[1]
    EX.check("sine amplitude is the object's distance from the axis",
             np.isclose(amp_clean*du, np.hypot(3.0, -4.0), rtol=0.01))


def calibration_panel(ax):
    pitch, na_rot, nv = 0.5, 32, 10
    na = 3*na_rot
    ang = np.linspace(0, 2*np.pi*na/na_rot, na, endpoint=False)
    z_rows = cal._z_arr(ang, pitch, nv)[0]
    vol = np.zeros((20, 20, 30), np.float32)
    vol[5:9, 11:16, 8:22] = 1.0
    vol[12:15, 4:8, 10:20] = 1.5
    sino = cal.par_fp_misaligned(vol, ang, z_arr=-z_rows)[:, 10:20, :]
    rows = np.arange(2, 6)
    shifts = np.linspace(-3, 3, 25)
    best = {}
    for true, col in ((0.0, "tab:blue"), (1.5, "tab:orange")):
        sh = rot.shift_sino(sino, np.full(na, true))     # move the axis
        cost = cal.calib_grid_search(sh, na_rot, pitch, shifts,
                                     v_int=rows)[0, 0, :, 0, 0, 0, 0, 0, 0]
        best[true] = shifts[cost.argmin()]
        ax.plot(shifts, cost/cost.max(), "-", color=col,
                label=f"axis offset {true:g} bins")
        ax.axvline(best[true], color=col, ls=":", lw=1)
    ax.set_xlabel("trial ax_shift [bins]")
    ax.set_ylabel("conjugate mismatch (normalised)")
    ax.legend(fontsize=7)
    ax.set_title("calib_grid_search over ax_shift (helical, pitch 0.5)\n"
                 "dips at whole bins: no interpolation blur there",
                 fontsize=9)
    for true, found in best.items():
        EX.check(f"calib_grid_search finds an axis offset of {true:g} bins",
                 np.isclose(found, true))


def helical_panels(axs):
    S = (2.0, -3.0, 0.0, 6.0)                         # sphere x, y, z, r
    nu, nv_axl, na_rot, nv = 40, 60, 36, 8
    u_arr, v_axl = vir.censpace(nu), vir.censpace(nv_axl)
    scan = Scan(na=4*na_rot, coverage=8*np.pi, pitch=1.0, collimation=nv)
    ang_axl = scan.ang_arr[:na_rot]
    sino_axl = asn.sphere_sino_par_3d(S, ang_axl, u_arr, v_axl, 1.0, 1.0,
                                      n_sub=2)        # (na_rot, nv_axl, nu)
    sino_hel = hel.axial_to_helical(sino_axl, nv, scan.ang_arr, na_rot,
                                    1.0)              # (na, nv, nu)

    ext = (0, 4*360, u_arr[0] - 0.5, u_arr[-1] + 0.5)
    vt.plot_image(sino_hel[:, nv//2, :], ax=axs[0], ticks=True, extent=ext,
                  aspect="auto", xtitle="angle [deg]", ytitle="u")
    axs[0].set_xticks([0, 360, 720, 1080, 1440])
    axs[0].set_title("helical sino[ia, 4, iu]: the sphere passes\nthrough "
                     "the rows as the table moves", fontsize=9)

    z_int = np.array([0.0, 3.5])
    nxt, prv = hel.helical_to_axial(sino_hel, scan, ang_axl, z_int)
    ia = 9
    for k, (z, col) in enumerate(zip(z_int, ("tab:blue", "tab:orange"))):
        exact = asn.sphere_sino_par_3d(S, ang_axl[ia:ia + 1], u_arr, [z],
                                       1.0, 1.0, n_sub=2)[0, 0, :]
        axs[1].plot(u_arr, exact, "-", color=col, lw=2.5, alpha=0.5,
                    label=f"exact, z = {z:g}")
        axs[1].plot(u_arr, nxt[ia, k, :], "--", color=col, lw=1,
                    label="helical_to_axial")
        rel = np.abs(nxt[ia, k, :] - exact).max()/exact.max()
        EX.check(f"slice z = {z:g} recovered from the helix to 5%",
                 rel < 0.05)
        EX.check(f"next and previous estimates agree at z = {z:g} (5%)",
                 np.abs(nxt[:, k, :] - prv[:, k, :]).max()
                 < 0.05*np.abs(nxt[:, k, :]).max())
    axs[1].set_xlabel("u")
    axs[1].set_ylabel("line integral")
    axs[1].legend(fontsize=7)
    axs[1].set_title(f"helical_to_axial, view {ia} "
                     f"({np.degrees(ang_axl[ia]):.0f} deg)", fontsize=9)
    EX.check("helical sinogram has the scan's views and rows",
             sino_hel.shape == (scan.na, nv, nu))


def main():
    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    rotation_panels(axs[0])
    calibration_panel(axs[1, 0])
    helical_panels(axs[1, 1:])
    fig.tight_layout()
    EX.save(fig, "sino.png")
    return EX.finish()


if __name__ == "__main__":
    sys.exit(main())
