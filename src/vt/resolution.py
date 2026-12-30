"""
Resolution graphs: feature profiles with their fitted models, fitted
widths with errors, pairwise blur differences, and MTFs.

Variables
---------
    profiles   list of (pos, prof, pos_model, model)   one per image, as
               vir.image.resolution.feature_profile returns
    fits       list of dict    fit results with sigma_<key> and
               err_sigma_<key> (vir.image.resolution.analyse_feature)
    pairs      list of dict    a, b, axis, d_sigma2, err
               (vir.image.resolution.blur_pairs)
    units      dict            unit per width key, e.g. {"z": "rows"}

Conventions
-----------
Every function draws plain arrays and dicts and never imports vir: the
numbers come from vir.image.resolution. Each takes ax= to draw into
existing axes and path= to save (when it made the figure), and returns
(fig, ax). Image i is drawn in colour C<i>.
"""

import matplotlib.pyplot as plt
import numpy as np

from vt.plot import label_axes, plot_lines, show_or_save


def _axes(ax):
    """Return (fig, ax, own): new axes unless ax is given."""
    if ax is None:
        fig, ax = plt.subplots()
        return fig, ax, True
    return ax.figure, ax, False


def _finish(fig, ax, own, path, dpi):
    """Grid, then lay out and save a figure this module made."""
    ax.grid(alpha=0.3)
    if own:
        fig.tight_layout()
    if own and path is not None:
        show_or_save(fig, path, dpi=dpi)
    return fig, ax


def _width_keys(fit):
    return [k[len("sigma_"):] for k in fit if k.startswith("sigma_")]


def plot_profiles(profiles, labels=None, title="", xtitle="", ytitle="",
                  data_alpha=1.0, ax=None, path=None, dpi=150):
    """
    Plot profiles through a feature as points, each with its fitted model
    as a line of the same colour.

    Parameters
    ----------
    profiles : sequence of (pos, prof, pos_model, model)
        One per image (vir.image.resolution.feature_profile).
    labels : sequence of str, optional
        Legend label per image (on the model line). Default: no legend.
    title, xtitle, ytitle : str, optional
        Plot and axis titles.
    data_alpha : float, optional
        Opacity of the data points. Default is 1.
    ax : matplotlib Axes, optional
        Draw into these axes.
    path : str or Path, optional
        Save to this file (only when the figure is made here).
    dpi : int, optional
        Resolution of the saved file. Default is 150.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    fig, ax, own = _axes(ax)
    for i, (pos, prof, pos_model, model) in enumerate(profiles):
        colour = [f"C{i}"]
        plot_lines(prof, pos, marker=".", linestyle="", color=colour, ax=ax)
        ax.lines[-1].set_alpha(data_alpha)
        plot_lines(model, pos_model, color=colour, ax=ax,
                   labels=None if labels is None else [labels[i]])
    label_axes(ax, title, xtitle, ytitle)
    return _finish(fig, ax, own, path, dpi)


def plot_widths(fits, names, units=None, title="fitted widths, +-1 error",
                ax=None, path=None, dpi=150):
    """
    Plot the fitted widths of every image with +-1 standard error.

    Parameters
    ----------
    fits : sequence of dict
        Fit results with sigma_<key> and err_sigma_<key>, same keys.
    names : sequence of str
        Image name per fit (x tick labels).
    units : dict, optional
        Unit per width key for the legend, e.g. {"xy": "px", "z": "rows"}.
    title : str, optional
        Plot title.
    ax, path, dpi : optional
        As in plot_profiles.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    units = units or {}
    fig, ax, own = _axes(ax)
    keys = _width_keys(fits[0])
    idx = np.arange(len(fits), dtype=float)
    for k, key in enumerate(keys):
        shift = 0.12*(2*k - (len(keys) - 1))
        unit = f" ({units[key]})" if key in units else ""
        plot_lines([f[f"sigma_{key}"] for f in fits], idx + shift,
                   err=[f[f"err_sigma_{key}"] for f in fits], linestyle="",
                   labels=[f"sigma_{key}{unit}"], color=[f"C{k}"], ax=ax)
    ax.set_xticks(idx, list(names))
    label_axes(ax, title, "", "sigma")
    return _finish(fig, ax, own, path, dpi)


def plot_blur_differences(pairs, units=None, n_err=2.0,
                          title="extra blur sigma_b^2 - sigma_a^2",
                          ax=None, path=None, dpi=150):
    """
    Plot the sigma^2 difference of every pair with +-n_err errors; a bar
    clear of 0 is a significant difference.

    Parameters
    ----------
    pairs : sequence of dict
        a, b, axis, d_sigma2, err per pair and width key
        (vir.image.resolution.blur_pairs).
    units : dict, optional
        Unit per width key, e.g. {"z": "rows"}; shown squared.
    n_err : float, optional
        Error bar length in standard errors. Default is 2.
    title : str, optional
        Plot title; "+-n_err errors" is added.
    ax, path, dpi : optional
        As in plot_profiles.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    units = units or {}
    fig, ax, own = _axes(ax)
    keys = list(dict.fromkeys(p["axis"] for p in pairs))
    labels = list(dict.fromkeys(f"{p['b']} - {p['a']}" for p in pairs))
    idx = np.arange(len(labels), dtype=float)
    ax.axhline(0.0, color="k", lw=0.8)
    for k, key in enumerate(keys):
        sel = [p for p in pairs if p["axis"] == key]
        unit = f" ({units[key]}^2)" if key in units else ""
        shift = 0.12*(2*k - (len(keys) - 1))
        plot_lines([p["d_sigma2"] for p in sel], idx + shift,
                   err=[n_err*p["err"] for p in sel], linestyle="",
                   labels=[f"{key}{unit}"], color=[f"C{k}"], ax=ax)
    ax.set_xticks(idx, labels, rotation=30, ha="right")
    label_axes(ax, f"{title}, +-{n_err:g} errors\n(bars clear of 0: "
               "significant)", "", "sigma^2 difference")
    return _finish(fig, ax, own, path, dpi)


def plot_mtf(mtfs, freqs, labels=None, level=None, xtitle="frequency",
             title="MTF", ax=None, path=None, dpi=150):
    """
    Plot one or more MTFs, optionally with a reference level (e.g. 0.1).

    Parameters
    ----------
    mtfs, freqs : sequence of (n,) array_like
        MTF and frequencies per image (vir.image.resolution.mtf_radial
        returns (mtf, freq)).
    labels : sequence of str, optional
        Legend label per MTF.
    level : float, optional
        Draw a horizontal line at this MTF value.
    xtitle, title : str, optional
        Axis and plot titles (give the frequency unit in xtitle).
    ax, path, dpi : optional
        As in plot_profiles.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    fig, ax, own = _axes(ax)
    for i, (m, f) in enumerate(zip(mtfs, freqs)):
        plot_lines(m, f, color=[f"C{i}"], ax=ax,
                   labels=None if labels is None else [labels[i]])
    if level is not None:
        ax.axhline(level, color="k", lw=0.8, ls="--")
    ax.set_ylim(0, 1.05)
    label_axes(ax, title, xtitle, "MTF")
    return _finish(fig, ax, own, path, dpi)
