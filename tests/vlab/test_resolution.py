"""Tests for vlab.resolution.compare_resolution."""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import vos  # noqa: E402
from vlab.resolution import compare_resolution, format_report  # noqa: E402


def _blob(shape, mu, sigma, d, seed):
    grid = np.meshgrid(*[np.arange(n)*dk for n, dk in zip(shape, d)],
                       indexing="ij")
    g = np.exp(-sum((x - m)**2/(2*s**2) for x, m, s in zip(grid, mu, sigma)))
    return 100 + 40*g + np.random.default_rng(seed).normal(0, 1, shape)


def test_compare_resolution_3d_writes_and_finds_blur(tmp_path, capsys):
    d = (1.0, 1.0, 0.5)
    vols = [_blob((56, 56, 40), (28.3, 27.6, 10.2), (1.6, 1.6, 2.0), d, 1),
            _blob((56, 56, 40), (28.3, 27.6, 10.2), (2.0, 2.0, 2.0), d, 2)]
    out = compare_resolution(vols, ["a", "b"], d, tmp_path/"res",
                             units={"z": "rows"})
    assert [p.name for p in out["files"]] == [
        "resolution_x_profiles.png", "resolution_z_profiles.png",
        "resolution_widths.png", "resolution_blur_differences.png",
        "resolution_compare.json"]
    assert all(p.exists() for p in out["files"])
    xy = next(p for p in out["pairs"] if p["axis"] == "xy")
    assert xy["significant"] and abs(xy["d_sigma2"] - 1.44) < 3*xy["err"]
    saved = vos.read_json(tmp_path/"res"/"resolution_compare.json")
    assert [v["name"] for v in saved["volumes"]] == ["a", "b"]
    text = capsys.readouterr().out
    assert "z in rows^2" in text and "b - a" in text


def test_compare_resolution_2d_no_files():
    vols = [_blob((60, 60), (30.2, 29.4), (1.5, 1.5), (1, 1), k)
            for k in range(2)]
    out = compare_resolution(vols, report=False)
    assert out["files"] == [] and [f["name"] for f in out["fits"]] == \
        ["v0", "v1"]
    assert len(out["fits"][0]["acf_halfwidth"]) == 2
    assert "acf_y" in format_report(out["fits"], out["pairs"])


def test_names_must_match():
    with pytest.raises(ValueError):
        compare_resolution([np.zeros((5, 5))]*2, ["only_one"], report=False)
