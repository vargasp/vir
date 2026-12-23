"""Tests for vt: files, ticks and plots (plots drawn off-screen)."""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PIL import Image  # noqa: E402

import vt  # noqa: E402

RNG = np.random.default_rng(3)


# ---- files ------------------------------------------------------------------
def test_tiff_round_trip_2d_and_suffix(tmp_path):
    img = RNG.random((8, 9)).astype(np.float32)
    (path,) = vt.write_tiff(img, tmp_path/"img")
    assert path.suffix == ".tif"
    assert np.array_equal(vt.read_tiff(path), img)


def test_tiff_stack_one_file_per_slice(tmp_path):
    vol = RNG.random((8, 9, 11)).astype(np.float32)
    paths = vt.write_tiff(vol, tmp_path/"vol.tif")
    assert [p.name for p in paths[:2]] == ["vol00.tif", "vol01.tif"]
    assert np.array_equal(vt.read_tiff(paths[3]), vol[:, :, 3])


def test_multipage_tiff_stack_and_frame(tmp_path):
    frames = RNG.random((3, 6, 7)).astype(np.float32)
    pages = [Image.fromarray(f) for f in frames]
    pages[0].save(tmp_path/"m.tif", save_all=True, append_images=pages[1:])
    assert vt.read_tiff(tmp_path/"m.tif").shape == (6, 7, 3)
    assert vt.read_tiff(tmp_path/"m.tif", axis=0).shape == (3, 6, 7)
    assert np.array_equal(vt.read_tiff(tmp_path/"m.tif", frame=1), frames[1])


def test_read_tiff_rows_crops_each_file(tmp_path):
    vol = RNG.random((10, 12, 4)).astype(np.float32)
    paths = vt.write_tiff(vol, tmp_path/"p")
    stack = vt.read_tiff_rows(paths, rows=(2, 5), cols=3)
    assert stack.shape == (4, 3, 1)
    assert np.array_equal(stack[:, :, 0], vol[2:5, 3, :].T)


def test_png_window_and_error(tmp_path):
    img = np.linspace(0, 1, 100).reshape(10, 10)
    path = vt.write_png(img, tmp_path/"w", vmin=0.0, vmax=1.0)
    arr = np.array(Image.open(path))
    assert path.suffix == ".png" and arr.max() == 65535 and arr.min() == 0
    with pytest.raises(ValueError):
        vt.write_png(img, tmp_path/"bad", vmin=1.0, vmax=0.0)


def test_gif_timing(tmp_path):
    path = vt.write_gif(RNG.random((5, 8, 8)), tmp_path/"a", fps=20)
    with Image.open(path) as im:
        assert im.n_frames == 5 and im.info["duration"] == 50


# ---- ticks ------------------------------------------------------------------
def test_round_sig_and_float_to_str():
    assert vt.round_sig(123456.0, 3) == 123000.0
    assert vt.float_to_str(0.000123456) == "0.000123"
    assert vt.float_to_str(1e-20) == "0"


def test_pi_labels():
    fmt = vt.multiple_formatter(2)
    assert [fmt(x, 0) for x in (0, np.pi/2, np.pi, -np.pi, 3*np.pi/2)] == [
        "$0$", r"$\frac{\pi}{2}$", r"$\pi$", r"$-\pi$", r"$\frac{3\pi}{2}$"]


# ---- plots ------------------------------------------------------------------
def test_plots_save_files(tmp_path):
    x = np.linspace(0, 1, 20)
    vt.plot_lines(np.c_[x, x**2], x, labels=["a", "b"], grid=True,
                  path=tmp_path/"lines")
    vt.plot_box(RNG.random((20, 3)), labels=["a", "b", "c"],
                path=tmp_path/"box")
    img = RNG.random((16, 16))
    fig, ax = vt.plot_image(img, ctitle="mu", pixel_grid=True,
                            text=[(1, 1, "A")], path=tmp_path/"img")
    vt.plot_image_grid(RNG.random((4, 8, 8)), 2, 2, path=tmp_path/"grid")
    vt.plot_binned_image(img, bins=(4, 4), xlabels=list("abcd"),
                         path=tmp_path/"bins")
    for name in ("lines", "box", "img", "grid", "bins"):
        assert (tmp_path/f"{name}.png").stat().st_size > 0


def test_import_changes_no_settings():
    import importlib

    before = dict(matplotlib.rcParams)
    importlib.reload(vt.plot)
    assert dict(matplotlib.rcParams) == before
    assert Image.MAX_IMAGE_PIXELS is not None
