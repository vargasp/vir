"""
Image files, read and written exactly as stored (rows first, row 0 at the
top of the file): TIFF images, stacks and sub-regions of projection
series; 16-bit PNG and animated GIF files.

Variables
---------
    path         str or Path        file to read or write
    paths        list of str/Path   series of files
    frame        int                frame of a multi-page TIFF
    axis         int                stacking axis of a multi-frame array
    rows, cols   int or (2,)        index, or [start, end) range
    max_pixels   int or None        Pillow's decompression-bomb limit; None
                                    lifts it for that read only
    vmin, vmax   float              intensity window
    fps          float              frames per second

Conventions
-----------
No reorientation here. vt.write_png and vt.write_gif take images as vir
and vt.plot_image do, img[ix, iy], turn them so a viewer shows x across
and y up, and call these. TIFF files hold data and are never reoriented,
so vt's TIFF functions are these. Missing suffixes are added and output
folders created (vos.paths rules).
"""

from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image

from vos.paths import ensure_parent, require_file, with_suffix


@contextmanager
def _pixel_limit(max_pixels):
    """Set Pillow's decompression-bomb limit, restoring it afterwards."""
    old = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        yield
    finally:
        Image.MAX_IMAGE_PIXELS = old


def _range(index, n):
    """Return [start, end) from None, an index, or a pair."""
    if index is None:
        return 0, n
    index = np.atleast_1d(np.asarray(index, dtype=int))
    if index.size == 1:
        return int(index[0]), int(index[0]) + 1
    return int(index[0]), int(index[1])


# ----------------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------------
def read_tiff(path, frame=None, axis=-1, max_pixels=None):
    """
    Return a TIFF image, one frame of it, or all its frames as a stack.

    Parameters
    ----------
    path : str or Path
        TIFF file.
    frame : int, optional
        Frame to read from a multi-page file. Default is all frames.
    axis : int, optional
        Axis along which several frames are stacked. Default is -1, the
        last axis: (rows, cols, n_frames).
    max_pixels : int, optional
        Pillow's decompression-bomb limit. Default is None: no limit, for
        large detector images.

    Returns
    -------
    img : ndarray
        (rows, cols) for one frame, else the stack, in the file's dtype.
    """
    with _pixel_limit(max_pixels), Image.open(require_file(path)) as im:
        if frame is not None:
            im.seek(frame)
            return np.array(im)
        if im.n_frames == 1:
            return np.array(im)
        frames = []
        for i in range(im.n_frames):
            im.seek(i)
            frames.append(np.array(im))
    return np.stack(frames, axis=axis)


def read_tiff_rows(paths, rows=None, cols=None, max_pixels=None):
    """
    Return a box of pixels from each image in a series, stacked.

    Only the box is decoded, which is much faster than reading whole images
    when a few detector rows are needed, for example to build sinograms
    from projection images.

    Parameters
    ----------
    paths : str, Path or list of them
        Image file(s), in stacking order.
    rows : int or (2,) array_like, optional
        Row index, or [start, end) range. Default is all rows.
    cols : int or (2,) array_like, optional
        Column index, or [start, end) range. Default is all columns.
    max_pixels : int, optional
        Pillow's decompression-bomb limit. Default is None: no limit.

    Returns
    -------
    stack : (n_files, n_rows, n_cols) float32 ndarray
        For one projection image per view, this is a vir sinogram
        (na, nv, nu).
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]

    with _pixel_limit(max_pixels):
        with Image.open(paths[0]) as im:
            n_cols, n_rows = im.size
        row0, row1 = _range(rows, n_rows)
        col0, col1 = _range(cols, n_cols)

        stack = np.empty((len(paths), row1 - row0, col1 - col0),
                         dtype=np.float32)
        for i, path in enumerate(paths):
            with Image.open(path) as im:
                stack[i] = np.array(im.crop((col0, row0, col1, row1)))
    return stack


# ----------------------------------------------------------------------------
# Writing
# ----------------------------------------------------------------------------
def write_tiff(img, path, axis=-1):
    """
    Write an image as a float32 TIFF, or a stack as one TIFF per slice.

    Parameters
    ----------
    img : (rows, cols) or 3-D array_like
        Image or stack, written as stored (no reorientation).
    path : str or Path
        Output file; ".tif" is added when it has no suffix. For a stack,
        slice i is written to "<stem><i>.tif", i zero-padded.
    axis : int, optional
        Slicing axis of a stack. Default is -1, the last axis.

    Returns
    -------
    paths : list of Path
        Files written.
    """
    img = np.asarray(img, dtype=np.float32)
    path = ensure_parent(with_suffix(path, ".tif"))
    if img.ndim == 2:
        Image.fromarray(img).save(path)
        return [path]

    img = np.moveaxis(img, axis, 0)
    n = img.shape[0]
    pad = len(str(n))
    paths = []
    for i, slc in enumerate(img):
        out = path.with_name(f"{path.stem}{i:0{pad}d}{path.suffix}")
        Image.fromarray(np.ascontiguousarray(slc)).save(out)
        paths.append(out)
    return paths


def write_png(img, path, vmin=None, vmax=None):
    """
    Write an array as a 16-bit greyscale PNG over an intensity window.

    Parameters
    ----------
    img : (rows, cols) array_like
        Picture rows as stored: row 0 is the top of the file. (vt.write_png
        takes img[ix, iy] and shows x across, y up.)
    path : str or Path
        Output file; ".png" is added when it has no suffix.
    vmin, vmax : float, optional
        Window mapped to 0 and 65535. Default is the image range.

    Returns
    -------
    path : Path

    Raises
    ------
    ValueError
        If vmax <= vmin.
    """
    arr = np.array(img, dtype=np.float32)        # a working copy
    if arr.ndim != 2:
        raise ValueError(f"img: expected a 2-D image, got shape {arr.shape}")
    vmin = arr.min() if vmin is None else vmin
    vmax = arr.max() if vmax is None else vmax
    if vmax <= vmin:
        raise ValueError("vmax: must be greater than vmin")

    np.clip(arr, vmin, vmax, out=arr)
    arr -= vmin
    arr *= 65535.0/(vmax - vmin)
    path = ensure_parent(with_suffix(path, ".png"))
    Image.fromarray(arr.astype(np.uint16)).save(path)
    return path


def write_gif(imgs, path, fps=24.0, vmin=None, vmax=None):
    """
    Write a stack of images as a looping animated GIF.

    Parameters
    ----------
    imgs : (n_frames, rows, cols) array_like
        Frames, first axis is time; each as stored, row 0 at the top.
        (vt.write_gif takes img[ix, iy] frames and shows x across, y up.)
    path : str or Path
        Output file; ".gif" is added when it has no suffix.
    fps : float, optional
        Frames per second. Default is 24.
    vmin, vmax : float, optional
        Window mapped to 0 and 255, shared by all frames. Default is 0 and
        the stack maximum (negative values are clipped).

    Returns
    -------
    path : Path
    """
    imgs = np.asarray(imgs, dtype=np.float32)
    vmin = 0.0 if vmin is None else vmin
    vmax = imgs.max() if vmax is None else vmax
    scaled = np.clip((imgs - vmin)/(vmax - vmin), 0.0, 1.0)*255.0
    frames = [Image.fromarray(np.ascontiguousarray(f).astype(np.uint8))
              for f in scaled]

    path = ensure_parent(with_suffix(path, ".gif"))
    frames[0].save(path, save_all=True, append_images=frames[1:],
                   duration=1000.0/fps, loop=0, optimize=False)
    return path
