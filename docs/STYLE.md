# Style guide

Every module in vir, vt, vos and xcompy follows these rules, agreed in the
2026 reset. New code follows them too; where older code disagrees, the rule
wins and the change goes into that package's `MIGRATION.md`.

## Names

Everything is lowercase `snake_case` except classes, module constants and
the geometry symbols listed below. A name says what the code returns or
does, never its version, date or backend.

| Kind | Rule | Examples |
|---|---|---|
| Package and module | Short lowercase noun for the job; no version numbers, backends or dates | `vir.sino.rotation`, `vir.image.psf`, `vir.proj.dd` (not `proj1`, `filt2`, `sirt_numba`) |
| Function returning a quantity | `<objects>_<quantity>`: the objects in argument order, then what is returned | `line_plane_inter`, `polygon_solid_angle`, `rect_rect_etendue` |
| Projector | `<method>_<fp or bp>_<geometry>_<dim>` | `dd_fp_cone_3d`, `rd_bp_par_2d` |
| Constructor or conversion | `<object>_from_<input>` builds; `<a>_to_<b>` converts; never `2` for "to" | `plane_from_points`, `cart_to_sph`, `helical_to_axial` |
| Function that acts | Verb first: `read_`, `write_`, `make_`, `fit_`, `estimate_`, `filter_`, `correct_` | `read_tiff_rows`, `fit_gaussian_2d`, `estimate_wobble` |
| Dimension | `_1d`, `_2d`, `_3d` suffix | `gaussian_2d` |
| Variants | One function with an option, or names that say how they differ; never numbered copies | one projector with `nu_lets`, not `createSinoLets2` to `createSinoLets5` |
| Private helper or numba kernel | Leading underscore; the public wrapper checks inputs and converts dtypes | `_sweep_1d`, `_aw_traverse_2d` |
| Class | CapWords noun; methods `snake_case` | `Spectrum`, `Scan.update_angles` |
| Module constant | `UPPER_SNAKE`, at the top of the module | `EPS`, `JOSEPH_STEP` |
| Exceptions to lowercase | `DSO` and `DSD`; single capitals for geometry objects | `P` plane, `S` sphere, `L` line, `C` circle, `V` polygon vertices |

## Variable library

A name is a stem plus an affix. Each stem means the same thing in every
module, and each module header lists the ones it uses. With a single-letter
stem there is no underscore (`nx`, `du`, `su`, `ix`); otherwise there is
one (`n_lets`, `d_pix`, `n_iter`).

### Affixes

| Affix | Meaning | Examples |
|---|---|---|
| `n*` | count | `nx`, `nu`, `na`, `n_iter` |
| `d*` | spacing or element size | `du`, `dv`, `d_pix` |
| `s*` | shift; detector shifts are in bins | `su`, `sv` |
| `i*` | index | `ix`, `iu`, `ia` |
| `*_arr` | 1-D array of sample centres | `u_arr`, `ang_arr` |
| `*_bnd_arr` | 1-D array of n + 1 boundaries | `x_bnd_arr` |
| `*_c`, `*_l`, `*_r`, `*_min`, `*_max` | centre, left, right, limits | `u_c`, `x_min` |
| `*_hat`, `*_vec` | unit vector, unnormalised vector | `u_hat`, `r_vec` |
| `*_org` | ray origin | `r_org` |
| `inv_*` | reciprocal | `inv_len` |
| `*_lets` | sub-samples of an element (detectorlets, sourcelets) | `nu_lets`, `u_lets_arr` |

### Stems

| Symbol | Meaning | Shape or unit |
|---|---|---|
| `img` | image or volume | `(nx, ny)` or `(nx, ny, nz)` |
| `sino` | sinogram | `(na, nu)` or `(na, nv, nu)` |
| `x`, `y`, `z` | Cartesian coordinates | length |
| `nx`, `ny`, `nz`; `dx`, `dy`, `dz` | image size; voxel size per axis | count; length |
| `d_pix` | voxel size when isotropic | length |
| `x_arr`, `x_bnd_arr` | voxel centres, voxel edges | `(nx,)`, `(nx + 1,)` |
| `ang`, `ang_arr`, `na` | gantry angle, all angles, their count | rad |
| `u`, `v` | detector axes: `u` in the rotation plane, `v` along z | length |
| `nu`, `nv`; `du`, `dv`; `su`, `sv` | detector bins, bin size, detector shift | count; length; bins |
| `DSO`, `DSD` | source-to-isocentre and source-to-detector distances | length |
| `p`, `o` | rotated image coordinates: along `u`, towards the source (projectors only) | length |
| `pt`, `pt0`, `pt1` | points | `(..., 3)` |
| `r_org`, `r_vec`, `r_hat` | ray or line origin, direction, unit direction | `(..., 3)` |
| `P`, `S`, `L`, `C`, `V` | plane, sphere, line, circle, polygon vertices | `(..., 4)`, `(..., 4)`, `(..., 2, 3)`, `(..., 4)`, `(..., n, 3)` |
| `r`, `az`, `el` | radius, azimuth from +x, elevation from the xy plane | length, rad, rad |
| `theta` | any other angle (cone half-angle, apex angle) | rad |
| `omega`, `T` | solid angle, etendue | sr, length² sr |
| `mu`, `rho` | linear attenuation, value or density multiplier | 1/length, any |
| `z_arr`, `pitch` | source z per view; table travel per rotation over the detector's z extent | length; dimensionless |

## Array layout and units

One layout and one set of units everywhere, so that no function needs a
transpose before another can use its output.

- **Images:** `img[ix, iy, iz]`, shape `(nx, ny, nz)`, centred on the
  origin. Voxel centres are `vir.censpace(nx, d_pix)`, edges
  `vir.boundspace(nx, d_pix)`. In index units the centre of an axis is at
  `(n - 1)/2`.
- **Display:** images are drawn and written as pictures with x across
  (left to right) and y up (bottom to top), like Cartesian axes:
  `vt.plot_image(img)` does this for `img[ix, iy]`. TIFF files hold data
  and are not reoriented.
- **Sinograms:** `(na, nu)` in 2-D and `(na, nv, nu)` in 3-D: each view
  `sino[ia]` is a detector frame, rows `v` and columns `u`, as a camera
  stores it and as tomopy and ASTRA order a frame. Anything else per
  detector bin (weights, ray end points, frustum volumes) uses the same
  `(nv, nu)` order. Function arguments keep the order
  `(nu, nv, du, dv, su, sv)`.
- **Line (translational) geometry:** `(nsrc_p, nsrc_z, nv, nu)` for
  `rd`, `dd` and `analytic_sino`: one bank of sources on the plane
  x = DSO facing a parallel detector bank at x = DSO - DSD. Views from
  other sides are the same call on `np.rot90(img, -k, axes=(0, 1))`.
- **Gantry:** the source sits at `DSO*(cos ang, sin ang, 0)` and the
  detector centre opposite it. The `u` axis is `(-sin ang, cos ang)` and
  `v` is z. Parallel-beam rays travel along `(cos ang, sin ang)`.
- **Angles:** radians everywhere. Degrees only at input/output edges, in
  names ending `_deg`.
- **Lengths:** world units, whatever `d_pix` is in. Docstrings write
  `[length]`, not mm or cm.
- **Energies (xcompy):** keV.
- **Shifts:** detector shifts (`su`, `sv`) are in bins; source shifts are
  in world units.
- **Sub-samples:** detectorlets of element `iu` are row `iu` of a
  `(nu, nu_lets)` array.
- **dtype:** projector inputs and outputs are float32 (converted by
  `pf.as_float32`). Geometry and analysis code keeps the caller's float64
  and says so in the docstring when it converts.
- **Broadcasting:** geometry and analysis functions accept leading `...`
  dimensions and broadcast them, as `analytic_geom` does.

## Module headers, docstrings and comments

- **Module header:** a docstring saying what the module does and listing
  the variables it uses. No shebang, no `-*- coding -*-` line, no
  `Created on` date and no `@author`: git records those.
- **Summary line:** one sentence, at most 72 characters, saying what is
  returned or done.
- **Docstrings:** numpy style. Parameters and Returns always; Raises,
  Notes, References and Examples when they add something. Shapes are
  written as `(na, nu) ndarray`; units go in brackets (`[rad]`,
  `[length]`); every optional argument states its default. Private helpers
  need one line.
- **Sections:** separate groups of functions with a line of dashes, the
  section name, a line of dashes.
- **Inline comments:** say why a line is there or what a formula is, not
  what Python does.
- **No dead code:** no commented-out code, string-literal blocks of old
  code or debug prints. Git keeps old versions.

## Code

- **Formatting:** PEP 8, lines up to 79 characters. Spaces around `=`,
  `+`, `-` and comparisons; none needed around `*`, `/` and `**` in short
  expressions (`DSO*cos_ang`).
- **Imports:** at the top, grouped standard library, third party, then the
  package itself, with absolute imports (`from vir.proj import pf`).
  `import numpy as np`. No `import *`, no `importlib.reload`.
- **Dependencies:** numpy and scipy everywhere; matplotlib only in vt,
  Pillow only in vos; numba optional, in vir's projectors and
  reconstruction. No scikit-image. The packages import each other only as
  the next rule allows.
- **No files in vir:** vir functions take arrays and numbers and return
  them; they never read or write the disk. Every file is read and written
  by vos (vt's image functions add the display orientation and call vos).
  Project data stays in the project.
- **Imports run one way:** vos and vir import nothing of ours; vt may
  import vos; vlab imports vir, vt and vos; nothing imports vlab. vt
  draws plain arrays and dicts (the resolution graphs take the results of
  vir functions, not vir objects), and vos returns plain arrays and dicts.
- **Paths follow vos's rules** (vos.paths docstring): check inputs with
  require_file / require_dir, create outputs with ensure_dir /
  ensure_parent, add suffixes with with_suffix, search with find_files /
  find_dirs (natural order, no hidden names), and turn paths written
  elsewhere into this machine's with native_path.
- **Script parameters live in JSON files read by vos.params:** a script
  with command-line options uses `vos.parse_params(parser, section)`, so
  every option can also come from `--config FILE ...`; a pipeline whose
  steps take sections uses `vos.load_params` and
  `vos.section_params(cfg, step, DEFAULTS)`. Unknown names are errors,
  never silent defaults. Every run writes `vos.write_params(params,
  out_dir)`, whose `config_used.json` repeats the run. Projects keep their
  own files (in `configs/`); vos keeps only the code.
- **vlab holds no calculations:** each step is a tested function of vir,
  vt or vos; vlab only ties them together into results and files.
- **Package data (xcompy only):** found with
  `Path(__file__).parent / "data"`, using the folder's exact case, opened
  with `with` and an explicit encoding.
- **No plotting in vir:** library modules do not import matplotlib.
- **Nothing runs on import:** a module defines constants, functions and
  classes only. It does not change global settings (`plt.rcParams`,
  `Image.MAX_IMAGE_PIXELS`), print, or load data. Runnable code goes under
  `if __name__ == "__main__":`, which Windows also requires for
  multiprocessing.
- **Where scripts live:** `scripts/` holds only the examples (figures and
  checks) and their runner. Scripts that produce results live in their
  project folders and call vlab, vir, vt and vos; an analysis several
  projects need becomes a vlab function.
- **Operating systems:** paths are `pathlib.Path` objects built with `/`,
  never with string separators; functions accept `str` or `Path`. No
  hard-coded user folders, drive letters or shell commands. File names
  match on disk with exact case.
- **NumPy:** vectorise instead of looping over pixels or views; convert
  inputs with `np.asarray` at the top; `x is None`, never `x == None`; no
  mutable defaults; never modify an input array unless the function takes
  an `out=` argument. Use `np.trapezoid`, not the removed `np.trapz`.
- **numba:** kernels are private (`_name`) with
  `@njit(fastmath=True, cache=True)`; a public wrapper converts dtypes and
  checks shapes. `njit` comes from `vir.proj.pf`, with its pure-Python
  fallback, so vir still imports without numba.
- **Errors:** raise `ValueError` or `TypeError` with a message naming the
  argument; use `warnings.warn`, never `print`, for recoverable problems;
  no bare `except`.
- **Tests:** `tests/<package>/` with pytest, against analytic results
  (`analytic_sino`, `analytic_geom`, NIST values) or a reference
  implementation.

## MIGRATION.md

Each package keeps a `MIGRATION.md` with one section per old module. Every
public name appears once: renamed, moved, merged or removed.

- **Names table:** old import path and name, new path and name, and
  renamed arguments.
- **Behaviour changes:** listed separately under each section, because
  they change results without any error: bug fixes, axis-order changes,
  unit changes and new defaults.
- **Removed names:** each says what replaces it, or that nothing does.
