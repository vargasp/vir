"""
Example: a whole resolution comparison in one call with vlab.

Run from a shell:

    python vlab_resolution.py [OUT_DIR] [--show]

It writes the four resolution graphs and resolution_compare.json to
OUT_DIR/vlab (default: ./figures/vlab), prints the report, and checks the
results, exiting with status 1 if a check fails.

vlab.resolution.compare_resolution does what vt_resolution.py spells out
step by step (vir fits, vt graphs, vos file). A project script needs only
to load its volumes in vir's layout and call it.
"""

import sys

import numpy as np

from _example import Example
from vlab.resolution import compare_resolution

EX = Example(sys.argv[1:])


def particle(sigma, seed, d=(1.0, 1.0, 0.5), shape=(56, 56, 40)):
    grid = np.meshgrid(*[np.arange(n)*dk for n, dk in zip(shape, d)],
                       indexing="ij")
    mu = (28.4, 27.7, 10.3)
    g = np.exp(-sum((x - m)**2/(2*s**2) for x, m, s in zip(grid, mu, sigma)))
    return 100 + 40*g + np.random.default_rng(seed).normal(0, 1.0, shape)


def main():
    vols = [particle((1.6, 1.6, 2.0), 1), particle((1.6, 1.6, 2.6), 2)]
    res = compare_resolution(vols, ["sharp", "soft_z"], (1.0, 1.0, 0.5),
                             EX.out_dir / "vlab", units={"z": "rows"})
    EX.check("five files written",
             len(res["files"]) == 5 and all(p.exists() for p in res["files"]))
    z = next(p for p in res["pairs"] if p["axis"] == "z")
    xy = next(p for p in res["pairs"] if p["axis"] == "xy")
    EX.check("soft_z - sharp: z blur found (2.6^2 - 2.0^2 = 2.76, 3 errors)",
             z["significant"] and abs(z["d_sigma2"] - 2.76) < 3*z["err"])
    # 'significant' means beyond 2 errors, which equal images pass about 1
    # time in 20 by chance; 3 errors is the fair test of "no blur added"
    EX.check("no extra blur in xy (within 3 errors)",
             abs(xy["d_sigma2"]) < 3*xy["err"])
    return EX.finish()


if __name__ == "__main__":
    sys.exit(main())
