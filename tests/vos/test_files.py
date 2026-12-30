"""Tests for vos.files: JSON and STL round trips."""

import json

import numpy as np
import pytest

import vos


def test_json_round_trip_with_numpy(tmp_path):
    obj = dict(a=np.float32(1.5), b=np.arange(3), c=[np.int64(2)],
               d=tmp_path, e={3, 1}, f=float("nan"), g="x")
    path = vos.write_json(obj, tmp_path / "sub" / "p.json")
    back = vos.read_json(path)
    assert back["a"] == 1.5 and back["b"] == [0, 1, 2] and back["c"] == [2]
    assert back["d"] == str(tmp_path) and back["e"] == [1, 3]
    assert np.isnan(back["f"]) and back["g"] == "x"
    assert list(tmp_path.joinpath("sub").iterdir()) == [path]   # no tmp left


def test_json_failure_keeps_old_file(tmp_path):
    path = vos.write_json({"ok": 1}, tmp_path / "p.json")
    with pytest.raises(TypeError):
        vos.write_json({"bad": object()}, path)
    assert vos.read_json(path) == {"ok": 1}
    assert len(list(tmp_path.iterdir())) == 1


def _tetra():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    faces = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]   # outward
    return v[np.array(faces)]


@pytest.mark.parametrize("binary", [True, False])
def test_stl_round_trip(tmp_path, binary):
    tri = 2.5*_tetra()
    path = vos.write_stl(tri, tmp_path / "t.stl", binary=binary)
    back = vos.read_stl(path)
    assert back.shape == (4, 3, 3) and np.allclose(back, tri, atol=1e-6)
    assert np.allclose(vos.read_stl(path, scale=2.0), 2*tri, atol=1e-6)


def test_stl_binary_header_and_size(tmp_path):
    path = vos.write_stl(_tetra(), tmp_path / "t.stl", name="cube")
    data = path.read_bytes()
    assert len(data) == 84 + 50*4 and data[:4] == b"cube"
    json.dumps(vos.read_stl(path).tolist())          # plain float64 values
