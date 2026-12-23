# vir

Python libraries for tomographic imaging and analysis, shared across
projects. The repository holds four packages:

| Package | What it does | Needs |
|---|---|---|
| `vir` | geometry, CT projectors (`vir.proj`), reconstruction (`vir.recon`), sinogram calibration and helical rebinning (`vir.sino`), image analysis (`vir.image`), phantoms | numpy, scipy; numba (optional) |
| `vt` | plotting, and all image file reading and writing | numpy, matplotlib, Pillow |
| `vos` | OS-agnostic file paths (macOS, Windows, Linux), including Box folders | standard library |
| `xcompy` | NIST XCOM attenuation, x-ray spectra, beam hardening, polychromatic line integrals | numpy, scipy |

vir does no plotting and never reads or writes files: that is vt's job, so
vir runs anywhere numpy does.

## Repository structure

```text
vir/
├── README.md
├── MIGRATION.md          what changed in the 2026 reset, and where to look
├── pyproject.toml
├── environment.yml
├── src/
│   ├── vir/
│   │   ├── __init__.py   core functions (vir.rebin, vir.censpace, ...)
│   │   ├── core.py, coords.py, acq.py, affine.py, analytic_geom.py
│   │   ├── phantoms.py
│   │   ├── proj/         projectors: rd, pd, dd, pf, analytic_sino
│   │   ├── recon/        filtration, fbp, sirt
│   │   ├── sino/         rotation, calibration, helical
│   │   ├── image/        masks, psf, resolution, polar, dering
│   │   ├── deprecated/   archived projectors (never imported by vir)
│   │   └── MIGRATION.md
│   ├── vt/               plot.py, files.py, ticks.py
│   ├── vos/              paths.py
│   └── xcompy/           attenuation.py, spectrum.py, beamhard.py,
│                         line_ints.py, data/
├── tests/                one folder per package
├── scripts/              example scripts (archive/ for old scratch)
├── docs/                 STYLE.md and reference papers
├── data/
└── notebooks/
```

## Purpose of folders

- `src/vir/`, `src/vt/`, `src/vos/`, `src/xcompy/`: importable library
  code
- `tests/`: automated tests for the libraries
- `scripts/`: runnable examples that use the libraries
  (see `scripts/README.md`)
- `docs/`: the style guide (`STYLE.md`) and reference papers for the
  methods
- `data/`: small sample or test data that should move with the repo
- `notebooks/`: Jupyter notebooks for exploration and trying new ideas

Two folders from the 2026 reset are temporary: `moved_out/` holds
project-specific code that left the library (move each folder into its
project), and `verify/` holds the scripts that compared the new code with
the old (delete it once you are happy with the reset).

## Create the environment

From the repository root:

```bash
conda env create -f environment.yml
conda activate vir
```

numba is optional. Without it the projectors run as plain Python: correct,
but much slower. To use the library without numba, remove that line from
`environment.yml` before creating the environment.

## Install the library in editable mode

From the repository root, with the environment active:

```bash
pip install -e .
```

This installs all four packages. Editable install means source changes are
picked up without reinstalling. With pip alone (no conda),
`pip install -e ".[numba,dev]"` also installs numba, pytest and IPython.

## Verify installation

```bash
python -c "import vir, vt, vos, xcompy; print(vir.__file__)"
```

## Run tests

From the repository root:

```bash
pytest
```

Tests that need numba are skipped when it is not installed.

## Quick start

```python
import numpy as np

import vir
import vt
import xcompy as xc

# Phantom: a disc of radius 20 in a 128 x 128 image
img = vir.phantoms.voxelize_circle((0.0, 0.0, 20.0), (128, 128))

# Parallel-beam sinogram (na, nu) and its FBP reconstruction
ang_arr = np.linspace(0, np.pi, 180, endpoint=False)
sino = vir.proj.dd.dd_fp_par_2d(img, ang_arr, nu=185)
rec = vir.recon.fbp.fbp_par_2d(sino, ang_arr, img.shape)
vt.plot_image(rec, title="FBP")

# Linear attenuation of water at 60 keV [1/cm]
mu = xc.linear_atten("H2O", 60.0)
```

After `import vir`, everything is reachable without further imports: core
functions at the top level (`vir.rebin`), flat modules one level down
(`vir.acq.Scan`), and modules in a folder two levels down
(`vir.proj.dd.dd_fp_par_2d`). Modules load the first time they are used,
so `import vir` is fast. vt, vos and xcompy put every public name at the
top level (`vt.plot_image`, `vos.native_path`, `xc.Spectrum`).

## Conventions

The full style guide is [`docs/STYLE.md`](docs/STYLE.md); the essentials:

- **Names:** `snake_case` functions and variables, `CapWords` classes.
  Counts start with `n` (`nx`, `na`, `nu`, `nv`), spacings with `d`
  (`d_pix`, `du`), shifts with `s` (`su`), arrays end in `_arr`
  (`ang_arr`, `u_arr`). Source-to-origin and source-to-detector distances
  are `DSO` and `DSD`.
- **Axes:** images are `[ix, iy, iz]`; sinograms are `(na, nu, nv)`
  (view, detector column, detector row).
- **Units:** angles in radians, energies in keV, lengths in the caller's
  unit (stated in each docstring).
- **Style:** numpy-style docstrings, lines of 79 characters or fewer,
  `pathlib` for paths so code runs on macOS, Windows and Linux.
- **Dependencies:** numpy, scipy, matplotlib and (optionally) numba only;
  Pillow only in vt.

## Upgrading code written for the old vir

The 2026 reset renamed most functions and fixed bugs that change results,
with no compatibility aliases. Start with [`MIGRATION.md`](MIGRATION.md):
it maps every old file to its new home and links to each package's notes
(`src/<package>/MIGRATION.md`), which list old and new names and the
behaviour changes.

## Spyder setup

This environment includes:

- `spyder-kernels`

If Spyder is installed in a separate `dev-tools` environment, you can still
point Spyder to this environment as the interpreter/kernel.

## Jupyter setup

This environment includes:

- `ipykernel`

Register it as a Jupyter kernel:

```bash
python -m ipykernel install --user --name vir --display-name "Python (vir)"
```

Then select `Python (vir)` inside Jupyter.

## Using this library from a project

Install the library in the target project environment:

```bash
conda activate project1
pip install -e /path/to/vir
```

Then project code can import it like:

```python
import vir
import vt
```

## Notebook imports

Notebooks should import package code normally, for example:

```python
import vir
from vir.proj import dd
```

Avoid manual path modifications like `sys.path.append(...)`.

## Notes

- Keep reusable logic in `src/`; project-specific code and data belong in
  the project
- vir functions take and return arrays: read and write files with vt in
  your own code
- Use notebooks for exploration, not as the main home of production code
- Keep only small, appropriate files in `data/`
