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


def test_png_shows_x_across_y_up(tmp_path):
    img = np.zeros((6, 4))            # nx = 6, ny = 4
    img[5, 0] = 1.0                   # x max, y min: lower right
    img[0, 3] = 0.5                   # x min, y max: upper left
    arr = np.array(Image.open(vt.write_png(img, tmp_path/"o")))
    assert arr.shape == (4, 6)        # picture rows = y, columns = x
    assert arr[-1, -1] == 65535       # bottom row, right column
    assert arr[0, 0] == 32767         # top row, left column


def test_gif_frames_x_across_y_up(tmp_path):
    imgs = np.zeros((2, 6, 4))
    imgs[:, 5, 0] = 1.0
    path = vt.write_gif(imgs, tmp_path/"o")
    with Image.open(path) as im:
        frame = np.array(im.convert("L"))
    assert frame.shape == (4, 6) and frame[-1, -1] == 255


def test_tiff_is_not_reoriented(tmp_path):
    img = RNG.random((6, 4)).astype(np.float32)
    path = vt.write_tiff(img, tmp_path/"t")[0]
    assert np.array_equal(np.array(Image.open(path)), img)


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


def test_plot_image_draws_x_across_y_up():
    import matplotlib.pyplot as plt
    img = np.zeros((6, 4))
    img[5, 0] = 1.0
    fig, ax = plt.subplots()
    vt.plot_image(img, ax=ax, extent=(0.0, 6.0, 0.0, 4.0))
    shown = ax.images[0].get_array()
    assert shown.shape == (4, 6)                  # rows = y, columns = x
    assert shown[0, 5] == 1.0                     # origin lower: row 0 = y 0
    assert ax.images[0].origin == "lower"
    assert ax.get_xlim() == (0.0, 6.0) and ax.get_ylim() == (0.0, 4.0)
    plt.close(fig)


def test_plot_image_into_axes_does_not_show_or_save(tmp_path):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2)
    out_fig, out_ax = vt.plot_image(RNG.random((5, 7)), ax=axs[1],
                                    path=tmp_path/"ignored")
    assert out_fig is fig and out_ax is axs[1]
    assert not (tmp_path/"ignored.png").exists()
    assert plt.fignum_exists(fig.number)
    plt.close(fig)
    with pytest.raises(ValueError):
        vt.plot_image(np.ones((2, 3, 4)))


def test_plot_image_grid_transposes_each_image(tmp_path):
    imgs = np.zeros((2, 6, 4))
    imgs[:, 5, 0] = 1.0
    fig, axes = vt.plot_image_grid(imgs, 2, 1, path=tmp_path/"g")
    for ax in axes.flat:
        assert ax.images[0].get_array().shape == (4, 6)


def test_plot_lines_overlays_into_axes_with_per_line_errors(tmp_path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    x = np.arange(5.0)
    vt.plot_lines(np.c_[x, 2*x], x, err=np.c_[0.1*x, 0.2*x],
                  marker="s", linestyle="", color=["C0", "C1"],
                  labels=["a", "b"], ax=ax, path=tmp_path/"ignored")
    xs = np.linspace(0, 4, 50)
    out_fig, out_ax = vt.plot_lines(xs**1.1, xs, color=["C0"], ax=ax)
    assert out_fig is fig and out_ax is ax
    assert not (tmp_path/"ignored.png").exists()
    assert len(ax.containers) == 2                 # two error-bar sets
    assert len(ax.lines) >= 3
    seg = ax.containers[1][2][0].get_segments()    # line b's error bars
    assert np.isclose(seg[4][1, 1] - seg[4][0, 1], 2*0.8)
    plt.close(fig)


def test_plot_lines_shared_error_bars(tmp_path):
    fig, ax = vt.plot_lines(np.arange(4.0), err=0.5, path=tmp_path/"e")
    assert (tmp_path/"e.png").exists()



# ---- vt.resolution -----------------------------------------------------------
def test_resolution_graphs(tmp_path):
    pos = np.linspace(-5, 5, 11)
    prof = [(pos, np.exp(-pos**2/4), np.linspace(-5, 5, 50),
             np.exp(-np.linspace(-5, 5, 50)**2/4))]*2
    fig, ax = vt.resolution.plot_profiles(prof, ["a", "b"], "x profile",
                                          data_alpha=0.5)
    assert len(ax.lines) == 4 and ax.lines[0].get_alpha() == 0.5
    fits = [dict(sigma_xy=1.5, err_sigma_xy=0.1, sigma_z=2.0, err_sigma_z=0.2),
            dict(sigma_xy=1.7, err_sigma_xy=0.1, sigma_z=2.1, err_sigma_z=0.2)]
    fig, ax = vt.resolution.plot_widths(fits, ["a", "b"], {"z": "rows"},
                                        path=tmp_path / "w.png")
    assert (tmp_path / "w.png").exists()
    assert [t.get_text() for t in ax.get_legend().get_texts()] == \
        ["sigma_xy", "sigma_z (rows)"]
    pairs = [dict(a="a", b="b", axis="xy", d_sigma2=0.6, err=0.2),
             dict(a="a", b="b", axis="z", d_sigma2=0.1, err=0.3)]
    vt.resolution.plot_blur_differences(pairs, {"z": "rows"},
                                        path=tmp_path / "d.png")
    assert (tmp_path / "d.png").exists()
    f = np.linspace(0, 0.5, 20)
    fig, ax = vt.resolution.plot_mtf([np.exp(-f*5)], [f], ["a"], level=0.1)
    assert ax.get_ylim() == (0, 1.05)
