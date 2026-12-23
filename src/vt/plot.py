"""
Plotting: line, box and image plots with one shared look, plus helpers for
labels, colour bars, scale bars and saving.

Every plot function draws a new figure, shows it (path=None) or saves and
closes it (path given), and returns (fig, ax).

Variables
---------
    ys, xs       (n,) or (n, n_lines)   y and x values of the lines
    img          (rows, cols)           image
    imgs         (n_img, rows, cols)    images
    vmin, vmax   float                  intensity window
    extent       (4,)                   (left, right, bottom, top) in data
                                        units
    path         str or Path            output file; ".png" is added when
                                        it has no suffix
    title, xtitle, ytitle, ctitle  str  plot, axis and colour-bar titles

Conventions
-----------
Importing vt changes no matplotlib settings; call set_style() for the
house style (600 dpi, serif fonts).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker
from mpl_toolkits.axes_grid1 import make_axes_locatable


# ----------------------------------------------------------------------------
# Style and helpers
# ----------------------------------------------------------------------------
def set_style(dpi=600, fonts=("Times New Roman", "DejaVu Serif")):
    """
    Apply the house figure style to matplotlib.

    Parameters
    ----------
    dpi : int, optional
        Figure resolution. Default is 600.
    fonts : sequence of str, optional
        Serif fonts in order of preference; the first one installed is
        used, and DejaVu Serif ships with matplotlib on every system.
    """
    plt.rcParams["figure.dpi"] = dpi
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = list(fonts)


def label_axes(ax, title="", xtitle="", ytitle=""):
    """Set the title (14 pt), axis titles (12 pt) and tick labels (10 pt)."""
    ax.tick_params(labelsize=10, labelcolor="black")
    ax.set_title(title, fontsize=14)
    ax.set_xlabel(xtitle, fontsize=12)
    ax.set_ylabel(ytitle, fontsize=12)


def remove_ticks(ax):
    """Remove the tick marks and tick labels of both axes."""
    ax.tick_params(length=0)
    ax.set_xticklabels([])
    ax.set_yticklabels([])


def add_colorbar(ax, im, title="", ticks=None):
    """
    Add a colour bar to the right of an image.

    Parameters
    ----------
    ax : matplotlib Axes
        Axes holding the image.
    im : matplotlib AxesImage
        The image, as returned by ax.imshow.
    title : str, optional
        Colour-bar title. Default is "".
    ticks : sequence of float, optional
        Tick values. Default is matplotlib's choice.

    Returns
    -------
    cbar : matplotlib Colorbar
    """
    cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.05)
    cbar = plt.colorbar(im, cax=cax, ticks=ticks)
    cbar.ax.set_ylabel(title)
    cbar.ax.tick_params(labelsize=10)
    return cbar


def add_scale_bar(ax, img, n_pix, label="10 \u03bcm"):
    """
    Draw a white scale bar n_pix pixels long in the image's lower right.

    Parameters
    ----------
    ax : matplotlib Axes
        Axes holding the image (drawn with origin="lower").
    img : (rows, cols) array_like
        The image, for its size.
    n_pix : float
        Bar length [pixels].
    label : str, optional
        Text under the bar. Default is "10 \u03bcm".
    """
    n_rows, n_cols = np.shape(img)
    x0, x1 = (0.95 - n_pix/n_cols)*n_cols, 0.95*n_cols
    y0, y1 = 0.05*n_rows, 0.0625*n_rows
    ax.plot([x0, x1], [y0, y0], "w-")
    ax.plot([x0, x0], [y0, y1], "w-")
    ax.plot([x1, x1], [y0, y1], "w-")
    ax.text(x0, 0.01*n_rows, label, fontsize=10, color="white")


def show_or_save(fig, path=None, dpi=1000):
    """
    Show a figure, or save it and close it.

    Parameters
    ----------
    fig : matplotlib Figure
        Figure.
    path : str or Path, optional
        Output file; ".png" is added when it has no suffix. Default is None:
        show the figure.
    dpi : int, optional
        Resolution of the saved file. Default is 1000.
    """
    if path is None:
        plt.show()
        return
    path = Path(path)
    if not path.suffix:
        path = path.with_suffix(".png")
    fig.savefig(path, bbox_inches="tight", dpi=dpi)
    plt.close(fig)


def _grid(ax, which, axis):
    """Draw thin black grid lines; axis is "x", "y" or anything for both."""
    ax.grid(which=which, axis=axis if axis in ("x", "y") else "both",
            linestyle="-", linewidth=0.25, color="k")


# ----------------------------------------------------------------------------
# Line and box plots
# ----------------------------------------------------------------------------
def plot_lines(ys, xs=None, err=None, title="", xtitle="", ytitle="",
               xlim=None, ylim=None, xticks=None, yticks=None,
               scale=("linear", "linear"), grid=False, grid_minor=False,
               color=None, marker="", linestyle="-", labels=None, path=None):
    """
    Plot one or more lines.

    Parameters
    ----------
    ys : (n,) or (n, n_lines) array_like
        y values; each column is a line.
    xs : (n,) or (n, n_lines) array_like, optional
        x values, shared or per line. Default is 0 ... n - 1.
    err : array_like, optional
        y error bars; when given, points are drawn with error bars.
    title, xtitle, ytitle : str, optional
        Plot and axis titles.
    xlim, ylim : (2,) array_like, optional
        Axis limits.
    xticks, yticks : array_like, optional
        Tick positions.
    scale : (2,) tuple of str, optional
        x and y axis scales. Default is ("linear", "linear").
    grid, grid_minor : bool or {"x", "y"}, optional
        Major and minor grid lines on both axes (True) or one axis.
    color : list, optional
        Colour per line. Default is matplotlib's cycle.
    marker, linestyle : str or list of str, optional
        Marker and line style, shared or per line.
    labels : str or list of str, optional
        Legend label per line; no legend when omitted.
    path : str or Path, optional
        Save to this file instead of showing.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes

    Raises
    ------
    ValueError
        If ys or xs has more than 2 dimensions.
    """
    ys = np.asarray(ys)
    if ys.ndim not in (1, 2):
        raise ValueError("ys: must have 1 or 2 dimensions")
    if ys.ndim == 1:
        ys = ys[:, np.newaxis]
    n, n_lines = ys.shape

    xs = np.arange(n) if xs is None else np.asarray(xs)
    if xs.ndim not in (1, 2):
        raise ValueError("xs: must have 1 or 2 dimensions")
    if xs.ndim == 1:
        xs = np.tile(xs, [n_lines, 1]).T

    if labels is None:
        labels = [""]*n_lines
    elif isinstance(labels, str):
        labels = [labels]
    color = [None]*n_lines if color is None else color
    marker = [marker]*n_lines if isinstance(marker, str) else marker
    linestyle = ([linestyle]*n_lines if isinstance(linestyle, str)
                 else linestyle)

    fig, ax = plt.subplots()
    for i in range(n_lines):
        if err is None:
            ax.plot(xs[:, i], ys[:, i], label=labels[i], marker=marker[i],
                    linestyle=linestyle[i], color=color[i])
        else:
            ax.errorbar(xs[:, i], ys[:, i], yerr=err, label=labels[i],
                        fmt="o", capsize=3, markersize=3, capthick=0.5,
                        elinewidth=0.5, ecolor="r")

    if labels[0] != "":
        ax.legend(loc=0, fontsize=10)
    if grid:
        _grid(ax, "major", grid)
    if grid_minor:
        _grid(ax, "minor", grid_minor)

    ax.set_xscale(scale[0])
    ax.set_yscale(scale[1])
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)
    if xticks is not None:
        ax.set_xticks(xticks)
    if yticks is not None:
        ax.set_yticks(yticks)

    label_axes(ax, title, xtitle, ytitle)
    show_or_save(fig, path)
    return fig, ax


def plot_box(samples, labels=None, remove_zeros=False, showfliers=True,
             title="", xtitle="", ytitle="", path=None):
    """
    Draw box plots, one per column of samples.

    Parameters
    ----------
    samples : (n, n_box) array_like
        Samples; each column is one box.
    labels : list of str, optional
        Label under each box.
    remove_zeros : bool, optional
        If True, trailing zeros in each column (padding) are dropped.
        Default is False.
    showfliers : bool, optional
        Draw outliers. Default is True.
    title, xtitle, ytitle : str, optional
        Plot and axis titles.
    path : str or Path, optional
        Save to this file instead of showing.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    samples = np.asarray(samples)
    if remove_zeros:
        samples = [samples[:np.count_nonzero(samples[:, i]), i]
                   for i in range(samples.shape[1])]

    fig, ax = plt.subplots()
    ax.boxplot(samples, showfliers=showfliers)
    label_axes(ax, title, xtitle, ytitle)
    if labels is not None:
        ax.set_xticklabels(labels)
    show_or_save(fig, path)
    return fig, ax


# ----------------------------------------------------------------------------
# Images
# ----------------------------------------------------------------------------
def plot_image(img, vmin=None, vmax=None, cmap="gray", extent=None,
               origin="lower", title="", xtitle="", ytitle="", ctitle="",
               ticks=None, aspect="equal", text=None, pixel_grid=False,
               path=None):
    """
    Display an image.

    Parameters
    ----------
    img : (rows, cols) array_like
        Image.
    vmin, vmax : float, optional
        Intensity window. Default is the image range.
    cmap : str or Colormap, optional
        Colour map. Default is "gray".
    extent : (4,) array_like, optional
        (left, right, bottom, top) in data units; ticks then show those
        units.
    origin : {"lower", "upper"}, optional
        Where row 0 is drawn. Default is "lower".
    title, xtitle, ytitle : str, optional
        Plot and axis titles.
    ctitle : str, optional
        Colour-bar title; a colour bar is drawn only when given.
    ticks : bool, optional
        Show ticks. Default is True with an extent, False without.
    aspect : str or float, optional
        Axes aspect. Default is "equal".
    text : list of (x, y, str), optional
        White labels drawn on the image.
    pixel_grid : bool, optional
        Draw a grid on the pixel edges. Default is False.
    path : str or Path, optional
        Save to this file instead of showing.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    img = np.asarray(img)
    vmin = np.min(img) if vmin is None else vmin
    vmax = np.max(img) if vmax is None else vmax

    fig, ax = plt.subplots()
    im = ax.imshow(img.T, vmin=vmin, vmax=vmax, interpolation="none",
                   cmap=cmap, extent=extent, origin=origin)
    label_axes(ax, title, xtitle, ytitle)

    if pixel_grid:
        ax.xaxis.set_minor_locator(ticker.IndexLocator(base=1.0, offset=0.0))
        ax.yaxis.set_minor_locator(ticker.IndexLocator(base=1.0, offset=0.0))
        ax.grid(which="minor", color="k", linestyle="-", linewidth=0.5)
    if not (extent is not None if ticks is None else ticks):
        remove_ticks(ax)
    if ctitle:
        add_colorbar(ax, im, ctitle, ticks=[vmin, vmax])
    ax.set_aspect(aspect)
    for x, y, label in (text or []):
        ax.text(x, y, label, fontsize=10, color="white")

    show_or_save(fig, path)
    return fig, ax


def plot_image_grid(imgs, n_col, n_row, vmin=None, vmax=None, cmap="gray",
                    extent=None, titles=None, xtitle="", ytitle="",
                    aspect="equal", text=None, path=None):
    """
    Display images in a grid with one shared intensity window.

    Parameters
    ----------
    imgs : (n_img, rows, cols) array_like
        Images, drawn row by row.
    n_col, n_row : int
        Grid size.
    vmin, vmax : float, optional
        Shared window. Default is the range of all images.
    cmap : str or Colormap, optional
        Colour map. Default is "gray".
    extent : (4,) array_like, optional
        (left, right, bottom, top) in data units; ticks are drawn only then.
    titles : list of str, optional
        Title per image.
    xtitle, ytitle : str, optional
        Axis titles for every image.
    aspect : str or float, optional
        Axes aspect. Default is "equal".
    text : list of (x, y, str), optional
        White labels drawn on every image.
    path : str or Path, optional
        Save to this file instead of showing.

    Returns
    -------
    fig, axes : matplotlib Figure and (n_row, n_col) array of Axes
    """
    imgs = np.asarray(imgs)
    vmin = np.min(imgs) if vmin is None else vmin
    vmax = np.max(imgs) if vmax is None else vmax
    titles = [""]*len(imgs) if titles is None else titles

    fig, axes = plt.subplots(n_row, n_col, squeeze=False)
    for i, (ax, img) in enumerate(zip(axes.flat, imgs)):
        ax.imshow(img, vmin=vmin, vmax=vmax, interpolation="none",
                  cmap=cmap, extent=extent, origin="lower")
        label_axes(ax, titles[i], xtitle, ytitle)
        if extent is None:
            remove_ticks(ax)
        ax.set_aspect(aspect)
        for x, y, label in (text or []):
            ax.text(x, y, label, fontsize=10, color="white")

    show_or_save(fig, path)
    return fig, axes


def plot_binned_image(arr, bins=None, vmin=None, vmax=None, title="",
                      xtitle="", ytitle="", ctitle="", xlabels=None,
                      ylabels=None, path=None):
    """
    Display a 2-D array as a grey image with grid lines between bins.

    Parameters
    ----------
    arr : (nx, ny) array_like
        Array, drawn with x across and y up (arr.T, origin lower).
    bins : (2,) tuple of int, optional
        Number of bins along x and y; each must divide the array size.
        Default is one bin per element.
    vmin, vmax : float, optional
        Intensity window. Default is the array range.
    title, xtitle, ytitle : str, optional
        Plot and axis titles.
    ctitle : str, optional
        Colour-bar title; a colour bar is drawn only when given.
    xlabels, ylabels : list of str, optional
        Label at the centre of each bin.
    path : str or Path, optional
        Save to this file instead of showing.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes

    Raises
    ------
    ValueError
        If a bin count does not divide the array size.
    """
    arr = np.asarray(arr)
    nx, ny = arr.shape
    nbx, nby = (nx, ny) if bins is None else bins
    if nx % nbx or ny % nby:
        raise ValueError("bins: must divide the array size")
    vmin = np.min(arr) if vmin is None else vmin
    vmax = np.max(arr) if vmax is None else vmax

    fig, ax = plt.subplots()
    im = ax.imshow(arr.T, origin="lower", cmap="gray", vmin=vmin, vmax=vmax)
    label_axes(ax, title, xtitle, ytitle)

    # Major ticks on the bin edges carry the grid; minor ticks the labels
    for axis, n, nb, labels in ((ax.xaxis, nx, nbx, xlabels),
                                (ax.yaxis, ny, nby, ylabels)):
        per_bin = n//nb
        axis.set_ticks(np.linspace(-0.5, n - 0.5, nb + 1))
        axis.set_ticklabels([])
        if labels is not None:
            axis.set_ticks(np.arange(nb)*per_bin + per_bin/2.0 - 0.5,
                           minor=True)
            axis.set_ticklabels(labels, minor=True)
    ax.tick_params(axis="both", which="minor", length=0.0, labelsize=6)
    ax.grid(visible=True, which="major", linestyle="-", linewidth=0.5,
            color="k")

    if ctitle:
        add_colorbar(ax, im, ctitle, ticks=[vmin, vmax])
    show_or_save(fig, path)
    return fig, ax
