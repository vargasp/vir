"""Compare the step-3 rewrite (vos, vt) with the originals (not shipped)."""
import ast
import importlib.util
import sys
import tempfile
import types
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np

VT_ORIG, VOS_ORIG, VIR_ORIG, NEW = (Path(p) for p in sys.argv[1:5])
sys.path.insert(0, str(NEW))
warnings.simplefilter("ignore")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ovt = load("ovt", VT_ORIG)
ovos = load("ovos", VOS_ORIG)
# sinogram.py imports vir.affine_transforms: give it the original
fake = types.ModuleType("vir")
sys.modules["vir"] = fake
sys.modules["vir.affine_transforms"] = load("oaff",
                                            VIR_ORIG/"affine_transforms.py")
osino = load("osino", VIR_ORIG/"sinogram.py")
del sys.modules["vir"], sys.modules["vir.affine_transforms"]
# images.py runs a script on import: take only its two definitions
src = (VIR_ORIG/"images.py").read_text()
tree = ast.parse(src)
ns = {"np": types.SimpleNamespace(**{**np.__dict__, "int": int}),
      "plt": __import__("matplotlib.pyplot", fromlist=["x"])}
for node in tree.body:
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        exec(compile(ast.Module([node], []), "images", "exec"), ns)

import vos
import vos.paths
import vt

res = {}
rng = np.random.default_rng(0)

# ---- ticks
for x in (0.0, 123456.0, -0.000123456, 3.14159, 999.95):
    res[f"round_sig({x})"] = vt.round_sig(x, 3) == ovt.round_sig(x, 3)
    res[f"float_to_str({x})"] = vt.float_to_str(x) == ovt.float2readablestr(x)
f_old = ns["multiple_formatter"](4)
f_new = vt.multiple_formatter(4)
res["multiple_formatter"] = all(f_old(x, 0) == f_new(x, 0)
                                for x in np.arange(-8, 9)*np.pi/4)

# ---- files
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    img = rng.random((20, 30)).astype(np.float32)
    vol = rng.random((20, 30, 12)).astype(np.float32)
    ovt.CreateTiffImage(img, str(tmp/"o2d"))
    vt.write_tiff(img, tmp/"n2d")
    res["write_tiff 2-D"] = np.array_equal(vt.read_tiff(tmp/"o2d.tif"),
                                           vt.read_tiff(tmp/"n2d.tif"))
    ovt.CreateTiffImage(vol, str(tmp/"o3d"))
    written = vt.write_tiff(vol, tmp/"n3d")
    res["write_tiff 3-D names"] = sorted(p.name for p in written) == sorted(
        p.name.replace("o3d", "n3d") for p in tmp.glob("o3d*.tif"))
    res["write_tiff 3-D data"] = all(
        np.array_equal(vt.read_tiff(p), vt.read_tiff(
            tmp/p.name.replace("n3d", "o3d"))) for p in written)
    paths = sorted(tmp.glob("o3d*.tif"))
    res["read_tiff_rows == sinogram.read_tiff_rows"] = np.array_equal(
        vt.read_tiff_rows(paths, rows=(3, 9), cols=(5, 25)),
        osino.read_tiff_rows([str(p) for p in paths], rows=[3, 9],
                             cols=[5, 25]))
    res["read_tiff_rows single row/col"] = np.array_equal(
        vt.read_tiff_rows(paths, rows=4, cols=7),
        osino.read_tiff_rows([str(p) for p in paths], rows=4, cols=7))
    res["read_tiff == ReadTiffImage"] = np.array_equal(
        vt.read_tiff(tmp/"n2d.tif"), ovt.ReadTiffImage(str(tmp/"n2d.tif")))
    # a multi-page TIFF
    from PIL import Image
    pages = [Image.fromarray(vol[:, :, i]) for i in range(4)]
    pages[0].save(tmp/"multi.tif", save_all=True, append_images=pages[1:])
    res["read_tiff stack == ReadTiffImage"] = np.allclose(
        vt.read_tiff(tmp/"multi.tif"), ovt.ReadTiffImage(str(tmp/"multi.tif")))
    res["read_tiff frame == ReadTiffImageStack"] = np.array_equal(
        vt.read_tiff(tmp/"multi.tif", frame=2),
        ovt.ReadTiffImageStack(str(tmp/"multi.tif"), 2))
    ovt.save_png(img, str(tmp/"o.png"), vmax=0.8, vmin=0.1)
    # write_png now takes img[ix, iy] and stores a picture (x across, y up):
    # the old file is the new one written from the picture-ordered array
    vt.write_png(img[::-1].T, tmp/"n.png", vmin=0.1, vmax=0.8)
    res["write_png(img[::-1].T) == save_png(img)"] = np.array_equal(
        np.array(Image.open(tmp/"o.png")), np.array(Image.open(tmp/"n.png")))
    vt.write_gif(np.moveaxis(vol, -1, 0), tmp/"anim", fps=10)
    with Image.open(tmp/"anim.gif") as im:
        res["write_gif frames and 100 ms per frame"] = (
            im.n_frames == 12 and im.info["duration"] == 100)

# ---- vos.native_path vs the original, with the same Box folder
home = Path.home()
box = home/"Box"
ovos.BOX_ROOT = box
vos.paths.box_root.cache_clear()
vos.paths.box_root.__wrapped__  # noqa: B018  (exists)
orig_box_root = vos.paths.box_root
vos.paths.box_root = lambda: box
cases = ["~/data/x.npy", "/home/alice/data/x.npy", "/Users/bob/data/x.npy",
         r"C:\Users\carol\data\x.npy", "Box/proj/x.npy",
         "/Users/bob/Library/CloudStorage/Box-Box/proj/x.npy",
         r"C:\Users\carol\Box\proj\x.npy", "data/sub/x.npy",
         r"data\sub\x.npy"]
for c in cases:
    res[f"native_path {c!r}"] = str(vos.native_path(c)) == \
        ovos.native_path(c)
res["native_path box=True"] = str(vos.native_path("proj/x", box=True)) == \
    str(box/"proj/x")
res["native_path absolute non-home kept"] = \
    vos.native_path("/opt/data/x") == Path("/opt/data/x")
vos.paths.box_root = orig_box_root

bad = [k for k, v in res.items() if not v]
print(f"{len(res)} checks, {len(bad)} failed")
for k in bad:
    print("  FAIL", k)
