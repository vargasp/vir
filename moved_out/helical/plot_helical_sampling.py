"""
Plot where a helical scan samples (angle, z): every view, views wrapped to
one rotation (2 pi), and views wrapped to half a rotation (pi). Shaded
bands mark the z range with full 360 and 180 degree data.

Moved out of vir in the 2026 reset (it belongs with the helical project)
and ported from the old vir/processing/plot_helical_sampling.py to the new
vir: vir.acq.Scan for the views and z positions, vir.censpace for the
detector rows and vt.multiple_formatter for the pi ticks. Run from a shell
with vir and vt installed:

    python plot_helical_sampling.py [OUT_DIR]

Writes P1_p<travel>.pdf, P2_... and P3_... to OUT_DIR (default: the current
folder). Pitch is the table travel per rotation over the detector height.
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

import vir
import vt


def recon_ranges(scan, v_arr):
    """
    Return the z ranges with full 360 and 180 degree data.

    Parameters
    ----------
    scan : vir.acq.Scan
        Helical scan.
    v_arr : (nv,) ndarray
        Detector row positions [length].

    Returns
    -------
    z360, z180 : tuple of float
        (z_min, z_max) of each range.
    """
    na_rot = int(scan.na_rot)
    z = scan.z_arr
    z360 = (z[na_rot - 1] + v_arr[0], z[-na_rot] + v_arr[-1])
    z180 = (z[na_rot//2 - 1] + v_arr[0], z[-(na_rot//2)] + v_arr[-1])
    return z360, z180


def wrapped_samples(scan, v_arr, na_wrap):
    """
    Return the distinct (angle, z) samples with views wrapped every na_wrap.

    Returns
    -------
    ang, z, count : (n,) ndarray
        Angle of the first wrap [radians], z [length], and how many views
        sample that (angle, z).
    """
    ang, z, count = [], [], []
    for ia in range(na_wrap):
        rows = np.add.outer(scan.z_arr[ia::na_wrap], v_arr).ravel()
        z_u, n_u = np.unique(rows, return_counts=True)
        ang.append(np.full(z_u.size, scan.ang_arr[ia]))
        z.append(z_u)
        count.append(n_u)
    return np.concatenate(ang), np.concatenate(z), np.concatenate(count)


def plot_samples(ang, z, out_file, title, count=None, z360=None, z180=None,
                 ang_max=2.0*np.pi, base_tick=np.pi/2.0):
    """Scatter (z, angle) samples, coloured by count, and save to out_file."""
    fig, ax = plt.subplots()
    if count is None:
        ax.plot(z, ang, "b.")
    else:
        for c in np.unique(count):
            idx = count == c
            ax.scatter(z[idx], ang[idx], marker=".", label=str(c))
        ax.legend(title="views")

    ax.yaxis.set_major_formatter(vt.multiple_formatter(
        denominator=int(round(np.pi/base_tick))))
    ax.yaxis.set_major_locator(MultipleLocator(base_tick))
    ax.set_ylim(-base_tick/4.0, ang_max)

    for rng, colour in ((z180, "yellow"), (z360, "green")):
        if rng is not None:
            ax.axvspan(rng[0], rng[1], alpha=0.2, color=colour)
            ax.axvline(rng[0], color="grey")
            ax.axvline(rng[1], color="grey")

    ax.set_title(title)
    ax.set_ylabel("Angle")
    ax.set_xlabel("z position")
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)


def main(out_dir=Path(".")):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 8 rows of 1, 10 views per rotation, 2 rotations, 8 rows per rotation
    nv, dv = 8, 1.0
    na_rot, n_rot = 10, 2
    pitch = 1.0
    v_arr = vir.censpace(nv, dv)
    scan = vir.acq.Scan(na=na_rot*n_rot, coverage=2.0*np.pi*n_rot,
                        pitch=pitch, collimation=nv*dv)
    travel = pitch*nv*dv
    z360, z180 = recon_ranges(scan, v_arr)
    tag = f"p{travel:g}"

    ang = np.repeat(scan.ang_arr, nv)
    z = np.add.outer(scan.z_arr, v_arr).ravel()
    plot_samples(ang, z, out_dir/f"P1_{tag}.pdf",
                 f"All views: pitch {pitch:g}", z360=z360, z180=z180,
                 ang_max=scan.coverage)

    ang, z, count = wrapped_samples(scan, v_arr, na_rot)
    plot_samples(ang, z, out_dir/f"P2_{tag}.pdf",
                 f"Views wrapped to 2$\\pi$: pitch {pitch:g}", count=count,
                 z360=z360, z180=z180)

    ang, z, count = wrapped_samples(scan, v_arr, na_rot//2)
    plot_samples(ang, z, out_dir/f"P3_{tag}.pdf",
                 f"Views wrapped to $\\pi$: pitch {pitch:g}", count=count,
                 z180=z180, ang_max=np.pi, base_tick=np.pi/4.0)


if __name__ == "__main__":
    main(*sys.argv[1:2])
