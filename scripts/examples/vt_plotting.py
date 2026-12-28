"""
Example: plotting and image files with vt, and its x-across, y-up image
convention.

Run from a shell:

    python vt_plotting.py [OUT_DIR] [--show]

It writes vt_orientation.png and a few files made by vt itself to OUT_DIR
(default: ./figures), reads the files back, and checks them, exiting with
status 1 if a check fails.

    vt_orientation.png  the same array drawn by vt.plot_image and by
                        matplotlib's imshow, with extent, a colour bar, a
                        scale bar and pi tick labels
    vt_lines.png, vt_grid.png, vt_binned.png
                        plot_lines, plot_image_grid and plot_binned_image
                        saving straight to a file (path=...)
    vt_picture.png, vt_movie.gif, vt_data.tif
                        write_png and write_gif store pictures (x across,
                        y up); write_tiff stores the array unchanged

The convention
--------------
vir indexes images img[ix, iy]. vt.plot_image draws axis 0 (x) left to
right and axis 1 (y) bottom to top, like Cartesian axes, so positive
angles turn counterclockwise. matplotlib's imshow instead draws axis 0 down
the page (rows). PNG and GIF files follow vt.plot_image; TIFF files hold
data and are not reoriented.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MultipleLocator
from PIL import Image

import vt
from _example import Example

EX = Example(sys.argv[1:])


def letter_l(nx=40, ny=30):
    """Return an nx x ny image of an L: stem along +y, foot along +x."""
    img = np.zeros((nx, ny))
    img[5:10, 5:25] = 1.0                 # stem: x 5-9, y 5-24
    img[5:30, 5:10] = 0.6                 # foot: x 5-29, y 5-9
    img[34, 25] = 0.3                     # a dot near (x max, y max)
    return img


def figure_orientation(img):
    nx, ny = img.shape
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.3))

    vt.plot_image(img, ax=axs[0], ticks=True, xtitle="x (axis 0)",
                  ytitle="y (axis 1)", ctitle="value",
                  extent=(-0.5, nx - 0.5, -0.5, ny - 0.5))
    vt.add_scale_bar(axs[0], img, 10, label="10 px")
    axs[0].set_title(f"vt.plot_image(img), img.shape = {img.shape}\n"
                     "x across, y up: the L stands upright", fontsize=9)

    axs[1].imshow(img, cmap="gray")
    axs[1].set_xlabel("column = axis 1")
    axs[1].set_ylabel("row = axis 0")
    axs[1].set_title("plt.imshow(img), for comparison:\nrows down the "
                     "page, so the L is flipped and turned", fontsize=9)

    # Physical units with extent, a scale bar and pi ticks
    d_pix = 0.25                                          # mm per pixel
    vt.plot_image(img, ax=axs[2], ticks=True, xtitle="x [mm]",
                  ytitle="angle [rad]",
                  extent=(0.0, nx*d_pix, 0.0, np.pi))
    axs[2].set_aspect("auto")
    axs[2].yaxis.set_major_formatter(FuncFormatter(
        vt.multiple_formatter(4)))
    axs[2].yaxis.set_major_locator(MultipleLocator(np.pi/4))
    axs[2].set_title("extent=(0, 10, 0, pi) with pi ticks\n"
                     "(vt.multiple_formatter)", fontsize=9)
    fig.tight_layout()
    EX.save(fig, "vt_orientation.png")

    shown = axs[0].images[0].get_array()
    EX.check("plot_image draws axis 0 across: picture is (ny, nx)",
             shown.shape == (ny, nx))
    EX.check("origin lower: picture row 0 is y = 0",
             shown[25, 34] == 0.3 and axs[0].images[0].origin == "lower")
    EX.check("multiple_formatter labels 3 pi / 4",
             vt.multiple_formatter(4)(3*np.pi/4, 0) == r"$\frac{3\pi}{4}$")


def figure_files(img):
    out = EX.out_dir
    x = np.linspace(0.0, 2*np.pi, 100)
    vt.plot_lines(np.c_[np.sin(x), np.cos(x)], x, labels=["sin", "cos"],
                  xtitle="angle", grid=True, path=out/"vt_lines")
    vt.plot_image_grid([img, img[::-1], img[:, ::-1], img[::-1, ::-1]],
                       2, 2, titles=["img", "img[::-1] (x flipped)",
                                     "img[:, ::-1] (y flipped)", "both"],
                       path=out/"vt_grid")
    vt.plot_binned_image(img, bins=(8, 6), path=out/"vt_binned")
    for name in ("vt_lines", "vt_grid", "vt_binned"):
        print(f"     wrote {out/name}.png")
        EX.check(f"{name}.png written", (out/f"{name}.png").stat().st_size
                 > 0)

    png = vt.write_png(img, out/"vt_picture")
    gif = vt.write_gif(np.stack([img, img*0.5]), out/"vt_movie", fps=2)
    tif = vt.write_tiff(img, out/"vt_data")[0]
    for path in (png, gif, tif):
        print(f"     wrote {path}")

    pic = np.array(Image.open(png))
    nx, ny = img.shape
    EX.check("write_png stores a picture: (ny, nx) pixels",
             pic.shape == (ny, nx))
    # the dot at (x=34, y=25) is near the top right of the picture
    EX.check("write_png: top row is y max, left column is x min",
             pic[ny - 1 - 25, 34] > 0 and pic[ny - 1 - 25, 34] < 65535)
    with Image.open(gif) as im:
        EX.check("write_gif: frames are (ny, nx) pictures, 2 frames",
                 np.array(im.convert("L")).shape == (ny, nx)
                 and im.n_frames == 2)
    EX.check("write_tiff / read_tiff round trip is exact (no reorienting)",
             np.array_equal(vt.read_tiff(tif), img.astype(np.float32)))


def main():
    img = letter_l()
    figure_orientation(img)
    figure_files(img)
    return EX.finish()


if __name__ == "__main__":
    sys.exit(main())
