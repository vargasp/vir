"""
Example: files with vos: the path rules (find, check, create), data files
(JSON and STL), and an STL mesh voxelised by vir.phantoms.

Run from a shell:

    python vos_files.py [OUT_DIR] [--show]

It writes params.json, octahedron.stl and vos_mesh.png to OUT_DIR
(default: ./figures) and checks the round trips and the voxelised volume,
exiting with status 1 if a check fails.

vir reads no files: vos loads the mesh as a (n_tri, 3, 3) array of
triangle vertices, and vir.phantoms.voxelize_mesh turns it into voxel
fractions. JSON files (calibration parameters, results) are written with
numpy values converted, and atomically, so an interrupted run never leaves
a half-written file.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

import vos
import vt
from _example import Example
from vir import phantoms

EX = Example(sys.argv[1:])


def octahedron(r):
    """Closed, outward triangle mesh of |x| + |y| + |z| <= r."""
    v = r*np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0],
                    [0, 0, 1], [0, 0, -1]], float)
    tri = []
    for ix in (0, 1):
        for iy in (2, 3):
            for iz in (4, 5):
                t = v[[ix, iy, iz]]
                n = np.cross(t[1] - t[0], t[2] - t[0])
                tri.append(t if n @ t.mean(0) > 0 else t[[0, 2, 1]])
    return np.array(tri)


def main():
    out = EX.out_dir

    # JSON: numpy values in, plain values out
    params = dict(center=np.float64(511.37), tilt_deg=np.float32(0.12),
                  shifts=np.array([0.5, -0.25]), pitch=1.0, name="sample A")
    path = vos.write_json(params, out / "params.json")
    back = vos.read_json(path)
    EX.check("JSON round trip: numpy values come back as plain numbers",
             back["center"] == 511.37 and back["shifts"] == [0.5, -0.25]
             and isinstance(back["tilt_deg"], float))

    # STL: write a mesh, read it back, voxelise it
    r = 9.0
    tri = octahedron(r)
    vos.write_stl(tri, out / "octahedron.stl")
    tri_back = vos.read_stl(out / "octahedron.stl")
    EX.check("STL round trip: 8 triangles, same vertices (float32 file)",
             tri_back.shape == (8, 3, 3)
             and np.allclose(tri_back, tri, atol=1e-5))
    exact = 4/3*r**3
    EX.check("mesh_volume = 4/3 r^3",
             abs(phantoms.mesh_volume(tri_back) - exact) < 1e-3)
    vol = phantoms.voxelize_mesh(tri_back, (24, 24, 24), d_pix=1.0, n_sub=4)
    EX.check("voxelised mesh holds the volume (to 0.5%)",
             abs(vol.sum() - exact) < 0.005*exact)

    fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    vt.plot_image(vol[:, :, 12], ax=axs[0], ticks=True,
                  title="voxelize_mesh, slice z = 0.5")
    vt.plot_image(vol[:, :, 18], ax=axs[1], ticks=True,
                  title="slice z = 6.5 (partial-volume edges)")
    fig.tight_layout()
    EX.save(fig, "vos_mesh.png")
    # Path rules: search in natural order, check with a helpful error
    series = vos.ensure_dir(out / "series")
    for i in (10, 2, 1):
        vos.write_png(np.arange(16.0).reshape(4, 4)*i, series / f"proj{i}")
    found = vos.find_files(series, "proj*.png")
    EX.check("find_files: natural order (proj1, proj2, proj10)",
             [f.stem for f in found] == ["proj1", "proj2", "proj10"])
    try:
        vos.require_dir(out / "seires" / "a")         # typo
        EX.check("require_dir names the nearest existing folder", False)
    except FileNotFoundError as err:
        EX.check("require_dir names the nearest existing folder",
                 str(out) in str(err))
    return EX.finish()


if __name__ == "__main__":
    sys.exit(main())
