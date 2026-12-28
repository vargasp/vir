"""
vt: visualization and image files. All plotting and all image reading and
writing for vir live here, so vir itself never touches matplotlib or the
disk. Depends on numpy and matplotlib (Pillow comes with matplotlib).

Modules
-------
plot    plot_lines, plot_box, plot_image, plot_image_grid,
        plot_binned_image, set_style and the helpers they use
files   read_tiff, read_tiff_rows, write_tiff, write_png, write_gif
ticks   round_sig, float_to_str, multiple_formatter, MultipleTicks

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

__all__ = ["read_tiff", "read_tiff_rows", "write_tiff", "write_png",
           "write_gif", "plot_lines", "plot_box", "plot_image",
           "plot_image_grid", "plot_binned_image", "set_style", "label_axes",
           "remove_ticks", "add_colorbar", "add_scale_bar", "show_or_save",
           "round_sig", "float_to_str", "multiple_formatter",
           "MultipleTicks"]
