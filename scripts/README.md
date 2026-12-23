# scripts

Example and analysis scripts that use vir, vt and xcompy. They are not
part of any package. Run them from a shell with `src` on `PYTHONPATH` (or
with the packages installed).

| Script | What it does |
|---|---|
| `sirt_square.py` | SIRT reconstruction of a cube in the translational square geometry (distance-driven projectors; numba for speed) |
| `plot_helical_sampling.py` | Plots where a helical scan samples (angle, z); writes three PDFs |
| `spectrum_example.py` | Loads a shipped x-ray spectrum with xcompy and prints its bins |

`archive/` holds old scratch scripts kept for reference. They do not run
as they are: each file's header says what it needs.
