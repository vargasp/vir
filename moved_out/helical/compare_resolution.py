"""
Compare resolution between reconstructions of the same object that are
slightly shifted relative to each other (e.g. different pitches with
separate calibrations).

Method: fit a 3-D Gaussian (free centre, sigma_xy, sigma_z, amplitude,
background) to a compact feature (small particle) in each volume. Because
each volume gets its own centre, shifts between volumes do not bias the
widths. The observed width is object (x) PSF, so differences of sigma^2
between volumes give the extra blur of one relative to the other; the
object's own size cancels.

Also reported:
  * the shift of each volume relative to the first (from the fitted
    centres);
  * background noise (std away from the feature) and contrast-to-noise;
  * noise correlation half-width in x, y and z (how strongly the
    rebin/recon smooths noise);
  * the smallest extra blur the data can detect (from the error of
    sigma^2).

Errors from the fit covariance are scaled up by sqrt(voxels per
independent noise sample), estimated from the noise autocorrelation,
because neighbouring voxels (and especially fine-z slices) are not
independent.

The calculations are vir.image.resolution's real-data functions
(find_feature, noise_std, noise_region, noise_acf_halfwidth,
noise_cell_size, fit_feature_gaussian, blur_difference); the graphs are
drawn with vt, one file per graph:

    resolution_x_profiles.png       x profiles through each feature, with
                                    the fitted Gaussians, aligned
    resolution_z_profiles.png       z profiles, likewise
    resolution_widths.png           fitted sigma_xy and sigma_z, +-1 error
    resolution_blur_differences.png sigma^2 differences of every pair,
                                    +-2 errors (significance)
    resolution_compare.json         every number above

Usage:
    python compare_resolution.py imp.npy --names p1 p1_conj p2 p2_conj \\
        --dz 0.1
    python compare_resolution.py imp.npy --centre 48 51 --skip p2

Array layout of the file: (n_volumes, z, y, x), as saved by the
normalisation pipeline. Each volume is turned into vir's vol[ix, iy, iz]
on loading. dz = z step in detector rows; x and y are in pixels.

Changed from the earlier version: --centre takes X Y (was Y X); the noise
block for the autocorrelation stops 15 pixels short of the feature (it
could reach across a small volume and include it); the noise cell uses
the y half-width as well as x and z; and the profile graphs account for
the averaging of the plotted data. Fits and noise are otherwise the same.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import vt
from vir.image import resolution as res
from vir.image.masks import box_mask

KEEP_OUT = 15          # pixels around the feature left out of the noise
HALF = 12              # half-width of the fitted window [pixels]


# ----------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------
def analyse_volume(vol, name, dz, c=None, model="xy_z"):
    """Fit one volume vol[ix, iy, iz]; return a dict of results."""
    vol = np.asarray(vol, dtype=np.float64)
    c = tuple(c) if c is not None else res.find_feature(vol)
    noise = res.noise_std(vol, box_mask(vol.shape[:2], c, KEEP_OUT))
    hw = res.noise_acf_halfwidth(res.noise_region(vol, c,
                                                  keep_out=KEEP_OUT))
    cell = res.noise_cell_size(hw)
    params, err, names = res.fit_feature_gaussian(
        vol, c, half=HALF, d_vox=(1.0, 1.0, dz), model=model, cell=cell)
    fit = dict(zip(names, params))
    fit_err = {f"err_{k}": v for k, v in zip(names, err)}
    return dict(name=name, cx=c[0], cy=c[1], **fit, **fit_err, noise=noise,
                cnr=fit["amp"]/noise, acf_x_px=hw[0], acf_y_px=hw[1],
                acf_z_rows=hw[2]*dz, cell=cell, _vol=vol)


def width_keys(row):
    """Return the fitted width names of a result ('xy', 'z' or x, y, z)."""
    return [k[len("sigma_"):] for k in row if k.startswith("sigma_")]


def pairs(rows):
    """Return the sigma^2 differences of every pair of volumes."""
    out = []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            a, b = rows[i], rows[j]
            for key in width_keys(a):
                d2, e2 = res.blur_difference(
                    a[f"sigma_{key}"], a[f"err_sigma_{key}"],
                    b[f"sigma_{key}"], b[f"err_sigma_{key}"])
                out.append(dict(a=a["name"], b=b["name"], axis=key,
                                d_sigma2=d2, err=e2,
                                significant=bool(abs(d2) > 2*e2),
                                detectable_sigma=float(np.sqrt(2*e2))))
    return out


def report(rows, diffs):
    """Print the table of fits and the pairwise blur differences."""
    ref = rows[0]
    keys = width_keys(ref)
    head = " ".join(f"{'sigma_' + k:>15s}" for k in keys)
    print(f"{'volume':10s} {head} {'noise':>9s} {'CNR':>5s} {'acf_x':>6s} "
          f"{'acf_z':>6s}   shift vs {ref['name']} (x, y, z rows)")
    for r in rows:
        widths = " ".join(f"{r['sigma_' + k]:8.3f}+-{r['err_sigma_' + k]:.3f}"
                          for k in keys)
        print(f"{r['name']:10s} {widths} {r['noise']:9.2e} {r['cnr']:5.1f} "
              f"{r['acf_x_px']:6.2f} {r['acf_z_rows']:6.2f}   "
              f"{r['x0'] - ref['x0']:+.2f} {r['y0'] - ref['y0']:+.2f} "
              f"{r['z0'] - ref['z0']:+.2f}")
    print("\nextra blur, sigma^2 difference (b - a); positive = b is "
          "blurrier (z in rows^2, x and y in px^2)")
    for d in diffs:
        sig = "significant" if d["significant"] else "not significant"
        print(f"  {d['b']:>8s} - {d['a']:<8s} {d['axis']:2s}: "
              f"{d['d_sigma2']:+.3f} +- {d['err']:.3f}  ({sig}; detectable "
              f"extra blur sigma > {d['detectable_sigma']:.2f})")


# ----------------------------------------------------------------------------
# Graphs (one file each)
# ----------------------------------------------------------------------------
def _sigmas(r):
    """Return (sigma_x, sigma_y, sigma_z) of a fit, either model."""
    sx = r.get("sigma_x", r.get("sigma_xy"))
    sy = r.get("sigma_y", r.get("sigma_xy"))
    return sx, sy, r["sigma_z"]


def graph_x_profiles(rows, dz, path):
    """x profile through each feature (5-slice mean in z), aligned."""
    fig, ax = plt.subplots()
    for i, r in enumerate(rows):
        colour = f"C{i}"
        w, start = res.feature_window(r["_vol"], (r["cx"], r["cy"]), HALF)
        sx, sy, sz = _sigmas(r)
        k = int(np.clip(round(r["z0"]/dz), 2, w.shape[2] - 3))
        yi = int(round(r["y0"] - start[1]))
        prof = w[:, yi, k - 2:k + 3].mean(axis=1)
        x = start[0] + np.arange(w.shape[0]) - r["x0"]
        # the fitted model, averaged over the same 5 slices
        z = (np.arange(k - 2, k + 3))*dz - r["z0"]
        dy = start[1] + yi - r["y0"]
        wz = np.exp(-z**2/(2*sz**2)).mean()*np.exp(-dy**2/(2*sy**2))
        xs = np.linspace(x[0], x[-1], 400)
        vt.plot_lines(prof, x, marker=".", linestyle="", color=[colour],
                      ax=ax)
        vt.plot_lines(r["amp"]*wz*np.exp(-xs**2/(2*sx**2)) + r["bg"], xs,
                      color=[colour], labels=[f"{r['name']}  sigma "
                                              f"{sx:.2f}"], ax=ax)
    vt.label_axes(ax, "x profile through the centre (5-slice mean), "
                  "aligned", "x - x0 [px]", "value")
    ax.grid(alpha=0.3)
    vt.show_or_save(fig, path, dpi=150)


def graph_z_profiles(rows, dz, path):
    """z profile through each feature (3 x 3 mean in x, y), aligned."""
    fig, ax = plt.subplots()
    for i, r in enumerate(rows):
        colour = f"C{i}"
        w, start = res.feature_window(r["_vol"], (r["cx"], r["cy"]), HALF)
        sx, sy, sz = _sigmas(r)
        xi = int(round(r["x0"] - start[0]))
        yi = int(round(r["y0"] - start[1]))
        prof = w[xi - 1:xi + 2, yi - 1:yi + 2, :].mean(axis=(0, 1))
        z = np.arange(w.shape[2])*dz - r["z0"]
        dx, dy = np.meshgrid(start[0] + np.arange(xi - 1, xi + 2) - r["x0"],
                             start[1] + np.arange(yi - 1, yi + 2) - r["y0"],
                             indexing="ij")
        wxy = np.exp(-dx**2/(2*sx**2) - dy**2/(2*sy**2)).mean()
        zs = np.linspace(z[0], z[-1], 400)
        vt.plot_lines(prof, z, color=[colour], ax=ax)
        vt.plot_lines(r["amp"]*wxy*np.exp(-zs**2/(2*sz**2)) + r["bg"], zs,
                      color=[colour], linestyle="--",
                      labels=[f"{r['name']}  sigma {sz:.2f}"], ax=ax)
    for line in ax.lines[::2]:
        line.set_alpha(0.5)
    vt.label_axes(ax, "z profile through the centre (3 x 3 mean), "
                  "aligned", "z - z0 [rows]", "value")
    ax.grid(alpha=0.3)
    vt.show_or_save(fig, path, dpi=150)


def graph_widths(rows, path):
    """Fitted widths of every volume, +-1 error."""
    keys = width_keys(rows[0])
    idx = np.arange(len(rows), dtype=float)
    fig, ax = plt.subplots()
    for k, key in enumerate(keys):
        unit = "rows" if key == "z" else "px"
        shift = 0.12*(2*k - (len(keys) - 1))
        vt.plot_lines([r[f"sigma_{key}"] for r in rows], idx + shift,
                      err=[r[f"err_sigma_{key}"] for r in rows],
                      linestyle="", labels=[f"sigma_{key} ({unit})"],
                      color=[f"C{k}"], ax=ax)
    ax.set_xticks(idx, [r["name"] for r in rows])
    vt.label_axes(ax, "fitted widths (object x PSF), +-1 error", "",
                  "sigma")
    ax.grid(alpha=0.3)
    vt.show_or_save(fig, path, dpi=150)


def graph_blur_differences(diffs, path):
    """sigma^2 difference of every pair, +-2 errors."""
    keys = list(dict.fromkeys(d["axis"] for d in diffs))
    labels = list(dict.fromkeys(f"{d['b']} - {d['a']}" for d in diffs))
    idx = np.arange(len(labels), dtype=float)
    fig, ax = plt.subplots()
    ax.axhline(0.0, color="k", lw=0.8)
    for k, key in enumerate(keys):
        sel = [d for d in diffs if d["axis"] == key]
        unit = "rows^2" if key == "z" else "px^2"
        shift = 0.12*(2*k - (len(keys) - 1))
        vt.plot_lines([d["d_sigma2"] for d in sel], idx + shift,
                      err=[2*d["err"] for d in sel], linestyle="",
                      labels=[f"{key} ({unit})"], color=[f"C{k}"], ax=ax)
    ax.set_xticks(idx, labels, rotation=30, ha="right")
    vt.label_axes(ax, "extra blur sigma_b^2 - sigma_a^2, +-2 errors\n"
                  "(bars clear of 0: significant)", "", "sigma^2 difference")
    ax.grid(alpha=0.3)
    vt.show_or_save(fig, path, dpi=150)


# ----------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.
                                 RawDescriptionHelpFormatter)
    ap.add_argument("array", type=Path,
                    help=".npy of shape (n_volumes, z, y, x)")
    ap.add_argument("--names", nargs="+")
    ap.add_argument("--dz", type=float, default=1.0,
                    help="z step in detector rows")
    ap.add_argument("--centre", nargs=2, type=int, metavar=("X", "Y"),
                    help="feature position (default: found automatically)")
    ap.add_argument("--skip", nargs="*", default=[],
                    help="volumes to leave out")
    ap.add_argument("--model", choices=("xy_z", "ortho"), default="xy_z",
                    help="xy_z: one sigma for x and y (default); ortho: "
                         "sigma_x, sigma_y and sigma_z")
    ap.add_argument("--out", type=Path, default=None,
                    help="folder for graphs and json (default: next to "
                         "the array)")
    args = ap.parse_args()

    arr = np.load(args.array, mmap_mode="r")
    names = args.names or [f"v{i}" for i in range(arr.shape[0])]
    if len(names) != arr.shape[0]:
        ap.error(f"{len(names)} names for {arr.shape[0]} volumes")
    out = args.out or args.array.parent
    out.mkdir(parents=True, exist_ok=True)

    rows = [analyse_volume(np.transpose(arr[i], (2, 1, 0)), name, args.dz,
                           args.centre, args.model)
            for i, name in enumerate(names) if name not in args.skip]
    diffs = pairs(rows)
    report(rows, diffs)

    graph_x_profiles(rows, args.dz, out/"resolution_x_profiles.png")
    graph_z_profiles(rows, args.dz, out/"resolution_z_profiles.png")
    graph_widths(rows, out/"resolution_widths.png")
    graph_blur_differences(diffs, out/"resolution_blur_differences.png")
    clean = [{k: (float(v) if isinstance(v, (np.floating, float)) else v)
              for k, v in r.items() if not k.startswith("_")} for r in rows]
    (out/"resolution_compare.json").write_text(
        json.dumps(dict(volumes=clean, pairs=diffs), indent=2,
                   default=float))
    print(f"\nwrote 4 graphs and resolution_compare.json to {out}")


if __name__ == "__main__":
    main()
