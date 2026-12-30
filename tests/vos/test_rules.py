"""Tests for the vos path rules (find, check, create) and vos.images."""

import numpy as np
import pytest
from PIL import Image

import vos
import vt


def test_require_file_and_dir(tmp_path):
    (tmp_path/"data").mkdir()
    f = tmp_path/"data"/"a.txt"
    f.write_text("x")
    assert vos.require_file(f) == f and vos.require_dir(tmp_path/"data")
    with pytest.raises(FileNotFoundError, match="nearest existing folder"):
        vos.require_file(tmp_path/"data"/"sub"/"b.txt")
    with pytest.raises(FileNotFoundError, match=str(tmp_path/"data")):
        vos.require_dir(tmp_path/"data"/"typo"/"deeper")
    with pytest.raises(FileNotFoundError, match="expected a file"):
        vos.require_file(tmp_path/"data")
    with pytest.raises(FileNotFoundError, match="expected a folder"):
        vos.require_dir(f)


def test_ensure_dir_parent_and_suffix(tmp_path):
    d = vos.ensure_dir(tmp_path/"a"/"b")
    assert d.is_dir() and vos.ensure_dir(d) == d          # exists: fine
    p = vos.ensure_parent(tmp_path/"x"/"y"/"out.json")
    assert p.parent.is_dir() and not p.exists()
    (tmp_path/"file").write_text("")
    with pytest.raises(FileExistsError):
        vos.ensure_dir(tmp_path/"file")
    assert vos.with_suffix("a/b", ".png").name == "b.png"
    assert vos.with_suffix("a/b.tif", ".png").name == "b.tif"


def test_find_natural_order_hidden_and_kinds(tmp_path):
    for name in ("img10.tif", "img2.tif", "IMG1.tif", ".hidden.tif",
                 "notes.txt"):
        (tmp_path/name).write_text("")
    (tmp_path/"sub10").mkdir()
    (tmp_path/"sub2").mkdir()
    (tmp_path/"sub2"/"img3.tif").write_text("")
    (tmp_path/".cache").mkdir()
    (tmp_path/".cache"/"img0.tif").write_text("")
    names = [p.name for p in vos.find_files(tmp_path, "*.tif")]
    assert names == ["IMG1.tif", "img2.tif", "img10.tif"]
    deep = vos.find_files(tmp_path, "*.tif", recursive=True)
    assert [p.relative_to(tmp_path).as_posix() for p in deep] == \
        ["IMG1.tif", "img2.tif", "img10.tif", "sub2/img3.tif"]
    assert len(vos.find_files(tmp_path, "*.tif", hidden=True)) == 4
    assert [p.name for p in vos.find_dirs(tmp_path)] == ["sub2", "sub10"]
    assert vos.find_files(tmp_path, "*.npy") == []
    with pytest.raises(FileNotFoundError):
        vos.find_files(tmp_path/"missing")


def test_vos_png_is_raw_and_vt_png_is_oriented(tmp_path):
    img = np.zeros((4, 3))                  # img[ix, iy]
    img[3, 2] = 1.0                         # x max, y max
    raw = vos.write_png(img, tmp_path/"raw" / "r")
    pic = np.asarray(Image.open(raw))
    assert raw.suffix == ".png" and pic.shape == (4, 3) and pic[3, 2] > 0
    oriented = np.asarray(Image.open(vt.write_png(img, tmp_path/"v")))
    assert oriented.shape == (3, 4) and oriented[0, 3] > 0   # top right
    assert vt.read_tiff is vos.read_tiff and vt.write_tiff is vos.write_tiff


def test_vos_gif_raw_frames(tmp_path):
    frames = np.zeros((2, 5, 6))
    frames[1, 0, 5] = 1.0
    path = vos.write_gif(frames, tmp_path/"g", fps=10)
    with Image.open(path) as im:
        im.seek(1)
        f = np.asarray(im.convert("L"))
    assert f.shape == (5, 6) and f[0, 5] > f[4, 0]
