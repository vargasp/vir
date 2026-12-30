# vt migration notes

Every change made to vt in the 2026 reset. vt is now three flat modules,
`vt.plot`, `vt.files` and `vt.ticks`; every public name is also available
as `vt.<name>`. Read the **behaviour changes** first: they alter results
without raising an error.

No compatibility aliases are kept: an old name raises `AttributeError`.

- [Images are drawn with x across and y up](#images-are-drawn-with-x-across-and-y-up)
- [Settings changed on import (removed)](#settings-changed-on-import-removed)
- [Plots (`vt.plot`)](#plots-vtplot)
- [Files (`vt.files`)](#files-vtfiles)
- [Ticks and numbers (`vt.ticks`)](#ticks-and-numbers-vtticks)

## Images are drawn with x across and y up

vt now draws images the way vir indexes them, `img[ix, iy]`, like
Cartesian axes: **axis 0 (x) runs left to right and axis 1 (y) bottom to
top**, so a positive angle turns counterclockwise. The old functions drew
an array as rows by columns (axis 0 up the page), as matplotlib's `imshow`
does.

- **`plot_image` and `plot_image_grid`** draw `img.T` with
  `origin="lower"`. An image that looked right before now appears
  transposed: pass `img.T` to get the old picture, or better, store the
  image as `[ix, iy]`. `extent` is `(x_min, x_max, y_min, y_max)`.
  `plot_binned_image` already drew this way.
- **`add_scale_bar`** takes `img` as `(nx, ny)`; the bar stays in the
  lower right and is `n_pix` long along x.
- **`write_png` and `write_gif`** store `img[ix, iy]` so an image viewer
  shows x across and y up, matching `plot_image`. Before, they wrote the
  array as rows by columns with row 0 at the top; `write_png(img[::-1].T)`
  writes the same file as the old `save_png(img)`. To write an array
  exactly as stored, use `write_tiff`, which is unchanged: TIFF files hold
  data and are never reoriented, and `read_tiff` returns them as stored.
- **New:** `plot_image(..., ax=ax)` draws into existing axes, for figures
  with several panels; it then neither shows nor saves.

## Settings changed on import (removed)

`import vt` used to set `figure.dpi = 600`, the font to Times New Roman, and
`PIL.Image.MAX_IMAGE_PIXELS = None` for every program that imported it.
Now nothing changes on import:

- call `vt.set_style()` for 600 dpi and serif fonts (Times New Roman,
  falling back to DejaVu Serif where it is not installed);
- `vt.read_tiff` and `vt.read_tiff_rows` lift Pillow's size limit for their
  own read only (`max_pixels=None`, the default).

## Plots (`vt.plot`)

Every plot function now returns `(fig, ax)`; `outfile` is now `path` (str
or `Path`; ".png" is added when it has no suffix).

| Old | New | Arguments |
| --- | --- | --- |
| `CreatePlot(ys, xs, err, title, xtitle, ytitle, xlims, ylims, xticks, yticks, scale, grid, grid_minor, color, marker, linestyle, labels, outfile)` | `plot_lines(...)` | `xlims` -> `xlim`, `ylims` -> `ylim`, `outfile` -> `path` |
| `CreateBoxPlot(samples, title, xtitle, ytitle, labels, outfile, remove_zeros, showfliers)` | `plot_box(samples, labels, remove_zeros, showfliers, title, xtitle, ytitle, path)` | order changed: pass by keyword |
| `CreateImage(image, window, ..., coords, outfile, text_strings, aspect, cmap)` | `plot_image(img, vmin, vmax, ..., extent, ..., text, path)` | `window=(lo, hi)` -> `vmin=lo, vmax=hi`; `coords` -> `extent`; `text_strings` -> `text` |
| `imshow(image, vmin, vmax, ..., cmap, ticks, xlim, ylim, extent, outfile)` | `plot_image(img, vmin, vmax, ..., cmap, extent, ticks, path)` | `xlim`, `ylim` (tick relabelling) -> `extent=(x0, x1, y0, y1)` |
| `imshow2(image, ...)` | `plot_image(img, ..., pixel_grid=True)` | |
| `CreateMotif(images, ncol, nrow, window, titles, ...)` | `plot_image_grid(imgs, n_col, n_row, vmin, vmax, titles=..., ...)` | `window` -> `vmin`, `vmax` |
| `hist_show(arr, window, bins, title, xtitle, ytitle, ctitle, xlabels, ylabels, outfile)` | `plot_binned_image(arr, bins, vmin, vmax, ...)` | `window` -> `vmin`, `vmax` |
| `scale_bar(ax, image, pixels, sb_label)` | `add_scale_bar(ax, img, n_pix, label)` | |
| `LabelPlot(ax, title, xtitle, ytitle)` | `label_axes(ax, title, xtitle, ytitle)` | |
| `RemoveTicks(ax)` | `remove_ticks(ax)` | |
| `FormatColorBar(ax, im, vmin, vmax, ctitle)` | `add_colorbar(ax, im, title, ticks=[vmin, vmax])` | |
| `DisplayPlot(fig, outfile)` | `show_or_save(fig, path, dpi=1000)` | |
| `FormatData`, `FormatLabels`, `FormatLines`, `FormatGrid`, `FormatAxes`, `FormatPlotTicks`, `FormatTicks`, `array2list` | removed | internal helpers, folded into the plot functions |
| (none) | `set_style(dpi, fonts)` | new |

### Behaviour changes

- **`imshow` ignored its `cmap` argument** and always used "inferno";
  `plot_image` uses the colour map given (default "gray").
- **`hist_show` ignored its window** for the image itself;
  `plot_binned_image` applies `vmin` and `vmax`.
- **`scale_bar` drew on the current axes** rather than the axes passed;
  `add_scale_bar` draws on `ax`.
- **`CreateMotif` failed without titles** (`titles=""`); titles are optional.
- **`imshow(xlim=, ylim=)` relabelled the ticks** with an off-by-one on the
  y axis; use `extent`, which places the ticks exactly.
- **`plot_lines` error bars** take one column per line (`err` of shape
  `(n, n_lines)`, or shared as before) and are drawn in each line's colour
  with its marker (default "o"); `CreatePlot` drew every line's bars in
  red from one shared `err`.
- **New:** `plot_lines(..., ax=ax)` draws into existing axes, so data
  points and fitted curves of different lengths can share a graph; it
  then neither shows nor saves.

## Files (`vt.files`)

| Old | New | Arguments |
| --- | --- | --- |
| `ReadTiffImage(infile)` | `read_tiff(path)` | new `axis`, `max_pixels` |
| `ReadTiffImageStack(infile, z)` | `read_tiff(path, frame=z)` | |
| `CreateTiffImage(image, outfile)` | `write_tiff(img, path, axis=-1)` | returns the paths written |
| `save_png(img, outfile, vmax, vmin)` | `write_png(img, path, vmin, vmax)` | order of `vmin`, `vmax` swapped: pass by keyword |
| `animated_gif(images, outfile, fps)` | `write_gif(imgs, path, fps, vmin, vmax)` | |
| `vir.sinogram.read_tiff_rows(infiles, rows, cols)` | `read_tiff_rows(paths, rows, cols)` | `infiles` -> `paths` |
| `vir.sinogram.read_file(fname, dirs)` | `read_tiff(Path(dirs)/fname)` | |
| `vir.sinogram.reads_gains(proj_dirs, gf_pre, gf_post)` | removed (project-specific file names) | `read_tiff` each file |

### Behaviour changes

- **Multi-page TIFF stacks** keep the file's dtype; `ReadTiffImage` returned
  float64. The stack is still on the last axis; `axis=0` puts frames first.
- **`animated_gif` wrote the wrong frame time** (`duration=n_frames/fps`
  instead of 1000/fps milliseconds) and saved float frames; `write_gif`
  writes 8-bit frames at the requested rate and prints nothing.
- **`read_tiff_rows` printed a progress counter**; it no longer prints.
- **`read_file` built paths with a leading separator**, which fails on
  Windows drives; `read_tiff` takes any `str` or `Path`.

## Ticks and numbers (`vt.ticks`)

| Old | New | Arguments |
| --- | --- | --- |
| `round_sig(x, sig)` | `round_sig(x, n_sig)` | `sig` -> `n_sig` |
| `float2readablestr(x, sig)` | `float_to_str(x, n_sig)` | `sig` -> `n_sig` |
| `vir.images.multiple_formatter(denominator, number, latex)` | `multiple_formatter(denominator, number, latex)` | unchanged |
| `vir.images.Multiple` | `MultipleTicks` | unchanged |

### Behaviour changes

- **`multiple_formatter` crashed on NumPy 1.24 and later** (`np.int`); it
  works again, with the same labels.

## New: resolution graphs (`vt.resolution`)

Graphs of `vir.image.resolution` results, from the helical project's
resolution script. They take plain arrays and dicts (vt never imports
vir), accept `ax=` and `path=`, and return `(fig, ax)`.

| Function | Draws |
| --- | --- |
| `plot_profiles(profiles, labels, ...)` | data points and fitted model per image, from `feature_profile` |
| `plot_widths(fits, names, units, ...)` | fitted sigmas with +-1 error |
| `plot_blur_differences(pairs, units, n_err=2, ...)` | sigma^2 differences of every pair, from `blur_pairs` |
| `plot_mtf(mtfs, freqs, labels, level, ...)` | MTF curves, from `mtf_radial` |

## Image files are read and written by vos

vt now imports vos. `vt.read_tiff`, `vt.read_tiff_rows` and
`vt.write_tiff` are `vos.images`' functions; `vt.write_png` and
`vt.write_gif` add the x-across, y-up orientation and call `vos.write_png`
and `vos.write_gif`. Results are unchanged. Writers, and
`vt.show_or_save`, now create the folder they write into.
