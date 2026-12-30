"""
Compare resolution between reconstructions of the same object that are
slightly shifted relative to each other (e.g. different pitches with
separate calibrations), from an impulse (small particle) in each volume.

The analysis is vlab.resolution.compare_resolution (method, graphs and
files are described there); this script loads the volumes and passes the
helical project's units.

Usage:
    python plot_imp_resolution.py imp.npy --names p1 p1_conj p2 p2_conj \\
        --dz 0.1
    python plot_imp_resolution.py imp.npy --centre 48 51 --skip p2

Array layout of the file: (n_volumes, z, y, x), as saved by the
normalisation pipeline. Each volume is turned into vir's vol[ix, iy, iz]
on loading. dz = z step in detector rows; x and y are in pixels.
"""

import argparse
from pathlib import Path

import numpy as np

from vlab.resolution import compare_resolution

UNITS = dict(x="px", y="px", xy="px", z="rows")


def plot_imp_resolutions(arr, dz=1.0, centre=None, out=None, model="xy_z",
                         skip=None, names=None, show_sigma=False):
    """Compare the volumes of arr (n_volumes, z, y, x); write the graphs and
    resolution_compare.json to out (default: the current folder)."""
    names = list(names) if names else [f"v{i}" for i in range(arr.shape[0])]
    keep = [i for i, n in enumerate(names) if n not in set(skip or ())]
    vols = [np.transpose(arr[i], (2, 1, 0)) for i in keep]  # -> [ix, iy, iz]
    return compare_resolution(vols, [names[i] for i in keep], (1.0, 1.0, dz),
                              out if out is not None else Path.cwd(),
                              centre, model, units=UNITS,
                              show_sigma=show_sigma)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("file", type=Path, help="(n_volumes, z, y, x) .npy file")
    p.add_argument("--names", nargs="+", help="name per volume")
    p.add_argument("--dz", type=float, default=1.0,
                   help="z step [detector rows]")
    p.add_argument("--centre", nargs=2, type=int, metavar=("X", "Y"),
                   help="feature position; default: found per volume")
    p.add_argument("--skip", nargs="+", default=(),
                   help="volumes to leave out")
    p.add_argument("--model", choices=("xy_z", "ortho"), default="xy_z")
    p.add_argument("--out", type=Path, help="output folder")
    p.add_argument("--sigma", action="store_true",
                   help="show the fitted sigma in the profile legends")
    a = p.parse_args(argv)
    plot_imp_resolutions(np.load(a.file, mmap_mode="r"), a.dz, a.centre,
                         a.out, a.model, a.skip, a.names, a.sigma)


if __name__ == "__main__":
    main()
