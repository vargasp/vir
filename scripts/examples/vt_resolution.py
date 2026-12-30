"""
Example: comparing resolution between noisy volumes of one small particle,
with vir.image.resolution (the numbers), vt.resolution (the graphs) and
vos (the results file).

Run from a shell:

    python vt_resolution.py [OUT_DIR] [--show]

It writes resolution_x_profiles.png, resolution_z_profiles.png,
resolution_widths.png, resolution_blur_differences.png and
resolution.json to OUT_DIR (default: ./figures), and checks that the
analysis finds the blur that was added, exiting with status 1 if a check
fails.

Three volumes of the same particle: "ref", "blur_xy" (extra Gaussian blur
of sigma 1.2 pixels in x and y) and "shifted" (as ref, moved by about a
pixel). Each gets its own fitted centre, so the shift does not change the
widths, and sigma^2 differences give the added blur with the particle's
own size cancelled.
"""

import sys

import numpy as np

import vos
import vt
from _example import Example
from vir.image import resolution as res

EX = Example(sys.argv[1:])
D_VOX = (1.0, 1.0, 0.5)              # x, y in pixels, z in rows
UNITS = dict(xy="px", z="rows")


def particle(sigma, mu, seed):
    """Gaussian particle on background with white noise, vol[ix, iy, iz]."""
    shape = (64, 64, 48)
    grid = np.meshgrid(*[np.arange(n)*d for n, d in zip(shape, D_VOX)],
                       indexing="ij")
    g = np.exp(-sum((x - m)**2/(2*s**2) for x, m, s in zip(grid, mu, sigma)))
    return 100 + 40*g + np.random.default_rng(seed).normal(0, 1.0, shape)


def main():
    s_obj, s_add = 1.6, 1.2
    s_blur = np.hypot(s_obj, s_add)
    vols = {"ref": particle((s_obj, s_obj, 2.0), (31.6, 32.3, 12.1), 1),
            "blur_xy": particle((s_blur, s_blur, 2.0), (31.6, 32.3, 12.1),
                                2),
            "shifted": particle((s_obj, s_obj, 2.0), (32.5, 31.4, 12.6), 3)}
    names = list(vols)
    fits = [res.analyse_feature(v, d_vox=D_VOX) for v in vols.values()]
    pairs = res.blur_pairs(fits, names)

    for axis, label, unit in ((0, "x", "px"), (2, "z", "rows")):
        profiles = [res.feature_profile(v, f, axis, d_vox=D_VOX)
                    for v, f in zip(vols.values(), fits)]
        fig, _ = vt.resolution.plot_profiles(
            profiles, names, f"{label} profile, aligned on each fit",
            f"{label} [{unit}]", data_alpha=0.6)
        EX.save(fig, f"resolution_{label}_profiles.png")
    fig, _ = vt.resolution.plot_widths(fits, names, UNITS)
    EX.save(fig, "resolution_widths.png")
    fig, _ = vt.resolution.plot_blur_differences(pairs, UNITS)
    EX.save(fig, "resolution_blur_differences.png")
    vos.write_json(dict(names=names, fits=fits, pairs=pairs),
                   EX.out_dir / "resolution.json")

    def pair(a, b, axis):
        return next(p for p in pairs
                    if (p["a"], p["b"], p["axis"]) == (a, b, axis))

    added = pair("ref", "blur_xy", "xy")
    EX.check("blur_xy - ref in xy is significant",
             added["significant"])
    EX.check("blur_xy - ref recovers the added sigma^2 = 1.44 (3 errors)",
             abs(added["d_sigma2"] - s_add**2) < 3*added["err"])
    EX.check("no added blur in z: blur_xy - ref in z not significant",
             not pair("ref", "blur_xy", "z")["significant"])
    EX.check("a shift alone adds no blur (shifted - ref, xy and z)",
             not pair("ref", "shifted", "xy")["significant"]
             and not pair("ref", "shifted", "z")["significant"])
    EX.check("fitted centres see the shift of ~0.9 px",
             abs(fits[2]["x0"] - fits[0]["x0"] - 0.9) < 0.1)
    EX.check("resolution.json reads back",
             vos.read_json(EX.out_dir / "resolution.json")["names"]
             == names)
    return EX.finish()


if __name__ == "__main__":
    sys.exit(main())
