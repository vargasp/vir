"""Tests for vos.paths, with a fake home and Box folder."""

from pathlib import Path

import pytest

import vos
from vos import paths


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A fake home folder with a Box folder, and a fresh box_root cache."""
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))          # used by expanduser
    monkeypatch.setenv("USERPROFILE", str(tmp_path))   # the same on Windows
    (tmp_path/"Box").mkdir()
    paths.box_root.cache_clear()
    yield tmp_path
    paths.box_root.cache_clear()


@pytest.mark.parametrize("written", [
    "/home/alice/data/x.npy", "/Users/bob/data/x.npy",
    r"C:\Users\carol\data\x.npy", "~/data/x.npy"])
def test_home_folders_map_to_this_home(home, written):
    assert vos.native_path(written) == home/"data"/"x.npy"


@pytest.mark.parametrize("written", [
    "Box/proj/x.npy", r"C:\Users\carol\Box\proj\x.npy",
    "/Users/bob/Library/CloudStorage/Box-Box/proj/x.npy"])
def test_box_paths_map_to_this_box(home, written):
    assert vos.native_path(written) == home/"Box"/"proj"/"x.npy"


def test_relative_and_box_relative(home):
    assert vos.native_path(r"data\sub\x") == Path("data", "sub", "x")
    assert vos.native_path("proj/x", box=True) == home/"Box"/"proj"/"x"


def test_other_absolute_paths_unchanged(home):
    assert vos.native_path("/opt/data/x") == Path("/opt/data/x")


def test_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    paths.box_root.cache_clear()
    assert vos.box_root() is None
    with pytest.raises(FileNotFoundError):
        vos.native_path("Box/x")
    with pytest.raises(ValueError):
        vos.native_path("")
    paths.box_root.cache_clear()
