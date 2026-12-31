# Migration notes for the 2026 reset

The 2026 reset reorganised the packages in `src/` (vir, vt, vos and
xcompy, and added vlab): consistent names, one style, numpy-style docstrings, no
scikit-image, and bug fixes. Breaking changes were allowed, and no
compatibility aliases are kept, so old code needs updating. Each package
has its own notes, with old and new names and, most important, the
**behaviour changes** that alter results without raising an error:

- [`src/vir/MIGRATION.md`](src/vir/MIGRATION.md): start with its list of
  the changes most likely to affect your results
- [`src/vt/MIGRATION.md`](src/vt/MIGRATION.md): plotting and image files
- [`src/vos/MIGRATION.md`](src/vos/MIGRATION.md): files and paths (now
  every file: JSON, STL, images as stored), the path rules, and script
  parameters in JSON files (`vos.params`, from tomo-tools' `config.py`)
- `src/vlab/`: new; analyses that combine vir, vt and vos (no old code
  maps to it except the helical project's resolution script)
- [`src/xcompy/MIGRATION.md`](src/xcompy/MIGRATION.md): attenuation,
  spectra, beam hardening and line integrals (now keV everywhere)

## Updating old code

1. Install the packages (see the README) and run your script; old names
   fail with `AttributeError`, `ImportError` or `ModuleNotFoundError`.
2. Look the old module up in the table below, then the old name in that
   package's notes.
3. Read the behaviour changes for every module you use, even where the
   code runs: the projectors' sinogram axis order, `[ix, iy]` image
   indexing, radians and several bug fixes change numbers silently, and
   vt now draws and writes images with x across and y up.

### Code written against the first reset package

The first reset package (December 2026) ordered 3-D sinograms
`(na, nu, nv)`. They are now `(na, nv, nu)` everywhere in vir, cone rays
from `vir.acq.ray_ends_circular` `(na, nv, nu, 3)`, and the calibration
matrices and centres `(view, v, u)`. Code that indexed `sino[:, :, iv]`
needs `sino[:, iv, :]`; arrays saved from that package convert with
`np.swapaxes(sino, -1, -2)`. Function arguments did not change. 2-D
sinograms `(na, nu)` are unaffected.

### The square geometry left vir

The four-sided square (translational) geometry, `dd_fp_square`,
`rd_fp_square`, `sphere_sino_square`, `polyhedron_sino_square`,
`ray_ends_square` and `scripts/sirt_square.py`, moved to the EGP project.
vir now has the one-sided **line geometry** (`*_fp_line`, `*_bp_line`,
`*_sino_line`), with irregular source positions, wide sources split into
sourcelets and per-bin sourcelet masks; EGP builds the square from four
line calls. New in the same change: `voxelize_polyhedron`,
`line_polyhedron_inter`, `vir.recon.wls` and `vir.recon.tv`. See
`src/vir/MIGRATION.md`, section "Square geometry -> line geometry".

## Where each old vir file went

The old vt, vos and xcompy were single files (`vt.py`, `vos.py`,
`xcompy.py`); their notes cover them. The old vir was a folder:

| Old file (in the old `vir/`) | New home |
|---|---|
| `__init__.py` | `vir` |
| `affine_transforms.py` | `vir.affine` |
| `analytic_geom.py` | `vir.analytic_geom` |
| `blur.py` | deleted ([why](src/vir/MIGRATION.md#archived-moved-out-and-deleted-files)) |
| `comp_vision.py` | `vir.affine` (homographies, warping), `vir.image.resolution` (Sobel); OpenCV drafts to `moved_out/comp_vision/` |
| `core/__init__.py` | `vir` |
| `core/core_funcs.py` | `vir.core`, `vir.coords`, `vir.acq`, `vir.image.masks` |
| `deprecated/__init__.py` | `vir/deprecated/__init__.py` (archived) |
| `deprecated/proj.py` | `vir/deprecated/proj.py` (archived) |
| `deprecated/proj_ctype.py` | `vir/deprecated/proj_ctype.py` (archived) |
| `deprecated/proj_cuda.py` | `vir/deprecated/proj_cuda.py` (archived) |
| `deprecated/proj_mp.py` | `vir/deprecated/proj_mp.py` (archived) |
| `deprecated/proj_numba.py` | `vir/deprecated/proj_numba.py` (archived) |
| `deprecated/projection_c (vargasp@uchicago.edu).c` | deleted ([why](src/vir/MIGRATION.md#archived-moved-out-and-deleted-files)) |
| `deprecated/projection_c.c` | `vir/deprecated/projection_c.c` (archived) |
| `dering.py` | `vir.image.dering` |
| `dering/0031-9155_54_12_018.pdf` | `docs/0031-9155_54_12_018.pdf` |
| `filtration.py` | `vir.recon.filtration` |
| `fwhm.py` | `vir.image.resolution` |
| `images.py` | `vt.ticks`; the rest to `moved_out/archive/wobble_views.py` |
| `intersection_sino.py` | `vir.proj.analytic_sino`; voxelised shapes to `vir.phantoms` |
| `iter/siddons.c` | `vir/deprecated/siddons.c` (archived) |
| `iter/siddons.h` | `vir/deprecated/siddons.h` (archived) |
| `iter/sirt_dd.py` | `vir.recon.sirt` |
| `iter/sirt_numba.py` | `vir.recon.sirt` |
| `mpct.py` | `vir/deprecated/mpct.py` (archived) |
| `phantoms.py` | `vir.phantoms`; Derenzo phantom to the derenzo project (`derenzo.phantom`) |
| `processing/Example_Scripts/spectrums_examples.py` | `scripts/examples/xcompy_spectrum.py` |
| `processing/P1_p8.pdf` | deleted ([why](src/vir/MIGRATION.md#archived-moved-out-and-deleted-files)) |
| `processing/P2_p8.pdf` | deleted ([why](src/vir/MIGRATION.md#archived-moved-out-and-deleted-files)) |
| `processing/P3_p8.pdf` | deleted ([why](src/vir/MIGRATION.md#archived-moved-out-and-deleted-files)) |
| `processing/SIRT/sirt.py` | `moved_out/pyramid/sirt.py` |
| `processing/SIRT/sirt_test_lets.py` | `moved_out/pyramid/sirt_test_lets.py` |
| `processing/beamhard.py` | `xcompy.beamhard` |
| `processing/filt2.py` | deleted ([why](src/vir/MIGRATION.md#archived-moved-out-and-deleted-files)) |
| `processing/geom.py` | deleted ([why](src/vir/MIGRATION.md#archived-moved-out-and-deleted-files)) |
| `processing/image_analysis.py` | `vir.image.resolution`, `vir.image.masks`, `vir.image.polar`, `vir.polyfit2d` |
| `processing/plot_helical_sampling.py` | the derenzo project, `scripts/helical_sampling_figure.py`, ported to the new vir |
| `processing/proj2.py` | `vir/deprecated/proj2.py` (archived); fan-beam backprojectors to `vir.recon.fbp` |
| `processing/reconstruction.py` | `vir.recon.fbp` |
| `processing/rot_img.py` | `moved_out/archive/rot_img.py` |
| `processing/sino_tools.py` | `xcompy.line_ints`; view and column arrays to `vir.acq` |
| `processing/spectrums.py` | `xcompy.spectrum` |
| `processing/sphere_test.py` | `moved_out/archive/sphere_test.py` |
| `processing/transformation.py` | `vir.image.polar` |
| `processing/vir_vert.py` | deleted ([why](src/vir/MIGRATION.md#archived-moved-out-and-deleted-files)) |
| `proj/__init__.py` | `vir.proj` |
| `proj/analytic_sino.py` | `vir.proj.analytic_sino` |
| `proj/dd.py` | `vir.proj.dd` |
| `proj/pd.py` | `vir.proj.pd` |
| `proj/pf.py` | `vir.proj.pf` |
| `proj/rd.py` | `vir.proj.rd` |
| `proj1.py` | `vir/deprecated/proj1.py` (archived) |
| `proj_geom.py` | `vir.acq` |
| `psf.py` | `vir.image.psf` |
| `rot_cal.py` | `vir.sino.rotation` |
| `sino_calibration.py` | `vir.sino.calibration` |
| `sinogram.py` | `vir.sino.rotation`; TIFF reading to `vt.files` |
| `test_vos.py` | `tests/vos/test_paths.py` |
| `trajectory.py` | `vir.sino.helical` |
| `tv.py` | `moved_out/archive/tv.py` |

Files outside the packages:

- `scripts/`: only the examples and their runner; scripts that produce
  results live in project folders.
- `moved_out/`: code that left the library, one folder per project
  (`pyramid/`, `comp_vision/`), plus `archive/` with old scratch scripts
  that need removed modules. Move each into its project, or delete it.
  `derenzo/` and `helical/` have gone to their projects: the Derenzo
  phantom and the helical sampling figure to the derenzo project,
  `plot_imp_resolution.py` to the helical project.
- `docs/`: reference papers.
- `verify/`: the scripts that compared the new code with the old code
  during the reset. They need the old sources and can be deleted once you
  are happy with the reset.
