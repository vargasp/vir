"""
Data files: JSON (parameters and results) and STL (triangle meshes).
Image files (PNG, GIF, TIFF) are in vt.

Variables
---------
    obj     dict, list, ...   JSON content; numpy arrays and scalars and
                              pathlib paths are converted on writing
    tri     (n_tri, 3, 3)     triangle mesh, vertices [length]
    path    str or Path       file

Conventions
-----------
Readers return plain Python and numpy objects, never vir types, so vos
does not depend on vir. JSON is written in full or not at all: the text
goes to a temporary file in the same folder that then replaces the target,
so an interrupted run never leaves a half-written parameter file.
"""

import json
import os
import tempfile
from pathlib import Path

import numpy as np

from vos.paths import ensure_parent, require_file


# ----------------------------------------------------------------------------
# JSON
# ----------------------------------------------------------------------------
def _to_json(x):
    """json.dumps default: numpy and pathlib objects to plain Python."""
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, (set, frozenset)):
        return sorted(x)
    raise TypeError(f"{type(x).__name__} is not JSON serialisable")


def write_json(obj, path, indent=2):
    """
    Write an object to a JSON file, atomically.

    numpy arrays become lists, numpy scalars Python numbers, paths strings
    and sets sorted lists; NaN and infinity are written as NaN, Infinity
    (as Python's json module does). The folder is created if needed.

    Parameters
    ----------
    obj : dict, list or other JSON content
        Content.
    path : str or pathlib.Path
        File; the suffix is not changed.
    indent : int or None, optional
        Indentation; None writes one line. Default is 2.

    Returns
    -------
    path : Path
        The file written.
    """
    text = json.dumps(obj, indent=indent, default=_to_json)
    path = ensure_parent(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.",
                               suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def read_json(path):
    """
    Return the content of a JSON file.

    Parameters
    ----------
    path : str or pathlib.Path
        File.

    Returns
    -------
    dict, list or other JSON content
        Lists stay lists: convert with np.asarray where an array is
        wanted.
    """
    return json.loads(require_file(path).read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------
# STL
# ----------------------------------------------------------------------------
_STL_RECORD = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])


def read_stl(path, scale=1.0):
    """
    Return the triangles of an STL file (ASCII or binary).

    Parameters
    ----------
    path : str or pathlib.Path
        STL file.
    scale : float, optional
        Factor applied to the coordinates (e.g. 1000 for metres -> mm).
        Default is 1.

    Returns
    -------
    tri : (n_tri, 3, 3) ndarray
        Vertices of each triangle (float64), in file order. Stored normals
        are ignored; the vertex order gives the orientation.
    """
    data = require_file(path).read_bytes()
    n_tri = int.from_bytes(data[80:84], "little") if len(data) >= 84 else -1
    if len(data) == 84 + 50*n_tri:                      # binary
        tri = np.frombuffer(data, _STL_RECORD, n_tri, 84)["v"].astype(float)
    else:
        words = data.decode("ascii", errors="replace").split()
        idx = [i for i, w in enumerate(words) if w == "vertex"]
        tri = np.array([[float(words[i + 1]), float(words[i + 2]),
                         float(words[i + 3])] for i in idx]).reshape(-1, 3, 3)
    return scale*tri


def write_stl(tri, path, binary=True, name="vos"):
    """
    Write triangles to an STL file.

    Parameters
    ----------
    tri : (n_tri, 3, 3) array_like
        Vertices of each triangle [length], counter-clockwise seen from
        outside.
    path : str or pathlib.Path
        File; the folder is created if needed.
    binary : bool, optional
        Binary (float32, compact) or ASCII STL. Default is True.
    name : str, optional
        Solid name (ASCII) or header text (binary). Default is "vos".

    Returns
    -------
    path : Path
        The file written.
    """
    tri = np.asarray(tri, dtype=float).reshape(-1, 3, 3)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.divide(nrm, length, out=np.zeros_like(nrm), where=length > 0)
    path = ensure_parent(path)
    if binary:
        rec = np.zeros(tri.shape[0], _STL_RECORD)
        rec["n"], rec["v"] = nrm, tri
        head = name.encode("ascii", errors="replace")[:80].ljust(80, b" ")
        path.write_bytes(head + np.uint32(tri.shape[0]).tobytes()
                         + rec.tobytes())
        return path
    lines = [f"solid {name}"]
    for t, n in zip(tri, nrm):
        lines.append(f"  facet normal {n[0]:.7e} {n[1]:.7e} {n[2]:.7e}")
        lines.append("    outer loop")
        lines += [f"      vertex {v[0]:.9e} {v[1]:.9e} {v[2]:.9e}"
                  for v in t]
        lines += ["    endloop", "  endfacet"]
    lines.append(f"endsolid {name}")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path
