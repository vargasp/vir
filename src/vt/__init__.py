"""
vt: visualization. All plotting for vir lives here, so vir itself never
touches matplotlib. Image files are read and written by vos; vt's image
functions add its display orientation. Depends on numpy, matplotlib and
vos.

Modules
-------
plot    plot_lines, plot_box, plot_image, plot_image_grid,
        plot_binned_image, set_style and the helpers they use
files   read_tiff, read_tiff_rows, write_tiff (vos's), write_png,
        write_gif (oriented, then vos)
ticks   round_sig, float_to_str, multiple_formatter, MultipleTicks
resolution  plot_profiles, plot_widths, plot_blur_differences, plot_mtf
        (graphs of vir.image.resolution results; used as vt.resolution.<f>)

Images are drawn as vir indexes them, img[ix, iy], with x across and y
up like Cartesian axes; PNG and GIF files are written the same way, and
TIFF files are not reoriented.

Importing vt changes no matplotlib or Pillow settings. Renamed functions
and behaviour changes are listed in MIGRATION.md next to this file.
"""

from vt.files import (read_tiff, read_tiff_rows, write_gif, write_png,
                      write_tiff)
from vt.plot import (add_colorbar, add_scale_bar, label_axes,
                     plot_binned_image, plot_box, plot_image, plot_image_grid,
                     plot_lines, remove_ticks, set_style, show_or_save)
from vt.ticks import MultipleTicks, float_to_str, multiple_formatter, round_sig

from vt import resolution  # noqa: E402,F401  (graphs: vt.resolution.<f>)

__all__ = ["read_tiff", "read_tiff_rows", "write_tiff", "write_png",
           "write_gif", "plot_lines", "plot_box", "plot_image",
           "plot_image_grid", "plot_binned_image", "set_style", "label_axes",
           "remove_ticks", "add_colorbar", "add_scale_bar", "show_or_save",
           "round_sig", "float_to_str", "multiple_formatter",
           "MultipleTicks", "resolution"]
