"""
Resolution comparisons: fit the same small feature in several images, find
the extra blur of each pair, and write the graphs and a results file.

Variables
---------
    vols     sequence of (nx, ny, nz) arrays   images of one feature, vir
                                               layout img[ix, iy, iz]
    names    sequence of str                   one per image
    d_vox    float or (3,)                     element size per axis
    units    dict                              unit per axis / width key
    out      str or Path                       output folder

Conventions
-----------
The numbers are vir.image.resolution's (analyse_feature, feature_profile,
blur_pairs), the graphs vt.resolution's and the files vos's; this module
only ties them together. Positions, widths and noise half-widths are in
d_vox units; each image is fitted with its own centre, so shifts between
images do not bias the widths, and sigma^2 differences give the extra
blur of one image against another with the feature's own size cancelled.

Files written to out:

    resolution_x_profiles.png        x profiles, aligned on each fit
    resolution_z_profiles.png        z profiles (3-D images)
    resolution_widths.png            fitted widths, +-1 error
    resolution_blur_differences.png  sigma^2 differences, +-2 errors
    resolution_compare.json          every number
"""

import numpy as np

import vos
import vt
from vir.image import resolution as res

DEFAULT_UNITS = dict(x="px", y="px", xy="px", z="px")


def compare_resolution(vols, names=None, d_vox=1.0, out=None, centre=None,
                       model="xy_z", half=12, keep_out=15, units=None,
                       show_sigma=False, report=True):
    """
    Compare the resolution of several images of the same compact feature.

    Parameters
    ----------
    vols : sequence of (nx, ny) or (nx, ny, nz) array_like
        Images in vir's layout, one feature each (memory-mapped arrays
        work).
    names : sequence of str, optional
        Name per image. Default is "v0", "v1", ...
    d_vox : float or array_like, optional
        Element size per axis, e.g. (1, 1, dz). Default is 1.
    out : str or Path, optional
        Output folder (created). Default writes no files.
    centre : (2,) array_like of int, optional
        Feature position (ix, iy), the same in every image. Default finds
        it in each image.
    model : {"xy_z", "ortho"}, optional
        Width model (vir.image.resolution.fit_feature_gaussian). Default
        is "xy_z".
    half, keep_out : int, optional
        Fitted window half-width and the pixels around the feature left
        out of the noise (x and y). Defaults are 12 and 15.
    units : dict, optional
        Unit per axis name ("x", "y", "z", "xy") for labels and the
        report. Default is pixels for every axis.
    show_sigma : bool, optional
        Add the fitted sigma to the profile legends. Default is False.
    report : bool, optional
        Print format_report. Default is True.

    Returns
    -------
    result : dict
        fits (list of dict: name and analyse_feature's values), pairs
        (blur_pairs) and files (list of Path written).
    """
    vols = list(vols)
    names = list(names) if names else [f"v{i}" for i in range(len(vols))]
    if len(names) != len(vols):
        raise ValueError(f"names: {len(names)} for {len(vols)} images")
    units = {**DEFAULT_UNITS, **(units or {})}
    ndim = np.ndim(vols[0])
    d = tuple(np.broadcast_to(np.asarray(d_vox, dtype=float), (ndim,)))

    fits = [dict(name=n, **res.analyse_feature(v, centre, d, half, keep_out,
                                               model))
            for n, v in zip(names, vols)]
    pairs = res.blur_pairs(fits, names)
    if report:
        print(format_report(fits, pairs, units))

    files = []
    if out is not None:
        out = vos.ensure_dir(out)
        for axis, label in ((0, "x"), (2, "z"))[:ndim - 1]:
            profiles = [res.feature_profile(v, f, axis, half, d_vox=d)
                        for v, f in zip(vols, fits)]
            key = _width_key(fits[0], label)
            labels = [f"{f['name']}  sigma {f['sigma_' + key]:.2f}"
                      if show_sigma else f["name"] for f in fits]
            path = out / f"resolution_{label}_profiles.png"
            vt.resolution.plot_profiles(
                profiles, labels, f"{label} profile", f"{label} "
                f"[{units[label]}]", data_alpha=0.5 if axis == 2 else 1.0,
                path=path)
            files.append(path)
        files.append(out / "resolution_widths.png")
        vt.resolution.plot_widths(fits, names, units,
                                  "fitted widths (object x PSF), +-1 error",
                                  path=files[-1])
        files.append(out / "resolution_blur_differences.png")
        vt.resolution.plot_blur_differences(pairs, units, path=files[-1])
        files.append(vos.write_json(dict(volumes=fits, pairs=pairs),
                                    out / "resolution_compare.json"))
    return dict(fits=fits, pairs=pairs, files=files)


def _width_key(fit, axis):
    """Return the width key that holds an axis ("x" -> "x" or "xy")."""
    keys = res.fit_width_keys(fit)
    return axis if axis in keys else "xy"


def format_report(fits, pairs, units=None):
    """
    Return the text table of fits and pairwise blur differences.

    Parameters
    ----------
    fits : sequence of dict
        compare_resolution's fits (name plus analyse_feature's values).
    pairs : sequence of dict
        compare_resolution's pairs.
    units : dict, optional
        Unit per axis name. Default is pixels.

    Returns
    -------
    str
    """
    units = {**DEFAULT_UNITS, **(units or {})}
    ref = fits[0]
    keys = res.fit_width_keys(ref)
    axes = "xyz"[:len(ref["acf_halfwidth"])]
    pos = [a for a in ("x0", "y0", "z0") if a in ref]
    head = " ".join(f"{'sigma_' + k:>15s}" for k in keys)
    acf = " ".join(f"{'acf_' + a:>6s}" for a in axes)
    lines = [f"{'image':10s} {head} {'noise':>9s} {'CNR':>5s} {acf}   "
             f"shift vs {ref['name']} ({', '.join(a[0] for a in pos)})"]
    for f in fits:
        widths = " ".join(f"{f['sigma_' + k]:8.3f}+-{f['err_sigma_' + k]:.3f}"
                          for k in keys)
        hw = " ".join(f"{h:6.2f}" for h in f["acf_halfwidth"])
        shift = " ".join(f"{f[a] - ref[a]:+.2f}" for a in pos)
        lines.append(f"{f['name']:10s} {widths} {f['noise']:9.2e} "
                     f"{f['cnr']:5.1f} {hw}   {shift}")
    unit_text = ", ".join(f"{k} in {units.get(k, 'px')}^2" for k in keys)
    lines.append(f"\nextra blur, sigma^2 difference (b - a); positive = b is "
                 f"blurrier ({unit_text})")
    for p in pairs:
        sig = "significant" if p["significant"] else "not significant"
        lines.append(f"  {p['b']:>8s} - {p['a']:<8s} {p['axis']:2s}: "
                     f"{p['d_sigma2']:+.3f} +- {p['err']:.3f}  ({sig}; "
                     f"detectable extra blur sigma > "
                     f"{p['detectable_sigma']:.2f})")
    return "\n".join(lines)
