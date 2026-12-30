"""
Image files in vt's display convention. The files themselves are read and
written by vos.images; vt adds the orientation.

Functions
---------
read_tiff, read_tiff_rows, write_tiff
    vos.images' functions: TIFF files hold data and are never reoriented.
write_png, write_gif
    Take images as vir and vt.plot_image do, img[ix, iy], and store them so
    a viewer shows x across and y up, as plot_image draws them.
    vos.write_png and vos.write_gif write arrays as stored instead.

Conventions
-----------
A picture's rows run top to bottom, so img[ix, iy] is stored as img.T
flipped vertically: the top row is the largest y.
"""

import numpy as np

from vos import images as _images
from vos.images import read_tiff, read_tiff_rows, write_tiff  # noqa: F401


def _to_picture(img):
    """Return img[ix, iy] as picture rows: top row = largest y."""
    return np.ascontiguousarray(np.asarray(img).T[::-1])


def write_png(img, path, vmin=None, vmax=None):
    """
    Write an image as a 16-bit greyscale PNG over an intensity window.

    Parameters
    ----------
    img : (nx, ny) array_like
        Image, img[ix, iy]; stored so a viewer shows x across and y up.
    path : str or Path
        Output file; ".png" is added when it has no suffix, and its folder
        is created.
    vmin, vmax : float, optional
        Window mapped to 0 and 65535. Default is the image range.

    Returns
    -------
    path : Path

    Raises
    ------
    ValueError
        If img is not 2-D or vmax <= vmin.
    """
    img = np.asarray(img)
    if img.ndim != 2:
        raise ValueError(f"img: expected a 2-D image, got shape {img.shape}")
    return _images.write_png(_to_picture(img), path, vmin, vmax)


def write_gif(imgs, path, fps=24.0, vmin=None, vmax=None):
    """
    Write a stack of images as a looping animated GIF.

    Parameters
    ----------
    imgs : (n_frames, nx, ny) array_like
        Frames, first axis is time; each stored so a viewer shows x across
        and y up.
    path : str or Path
        Output file; ".gif" is added when it has no suffix, and its folder
        is created.
    fps : float, optional
        Frames per second. Default is 24.
    vmin, vmax : float, optional
        Window mapped to 0 and 255, shared by all frames. Default is 0 and
        the stack maximum (negative values are clipped).

    Returns
    -------
    path : Path
    """
    frames = np.asarray(imgs)
    return _images.write_gif(np.stack([_to_picture(f) for f in frames]),
                             path, fps, vmin, vmax)
