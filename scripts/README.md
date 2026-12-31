# scripts

Examples of vir, vt, vos, vlab and xcompy. They are not part of any
package.
Run them from a shell with the packages installed (`pip install -e .` at
the repo root).

## Examples

`examples/` holds one script per module or group of modules. Each draws
figures that show how the module works and what its conventions are, and
checks the numbers behind them. They are not run by pytest, but each exits
with status 1 when a check fails, so they double as tests:

```bash
python scripts/run_examples.py figures         # all, figures in ./figures
python scripts/examples/vir_affine.py --show   # one, on screen
```

All of them take about a minute without numba.

| Example | What it shows |
|---|---|
| `vir_core.py` | `vir` core and `vir.coords`: pixel centres and edges (`censpace`, `boundspace`), how `img[ix, iy]` is drawn, `rebin`, polar and spherical coordinates, `sample_circle`, `sample_sphere`, `polyfit2d` |
| `vir_acq.py` | `vir.acq`: the gantry (source, detector, the u axis) for parallel and fan beams, helical source paths for several pitches |
| `vir_affine.py` | `vir.affine`: translation, rotation and scaling about the corner and the centre, the order of a product, 3-D rotations, homographies (tilts) |
| `vir_analytic_geom.py` | `vir.analytic_geom`: line and plane intersections with a sphere; solid angle and etendue against Monte Carlo |
| `vir_phantoms.py` | `vir.phantoms`: partial-volume circles and spheres (exact totals), a `Phantom` of several spheres |
| `vir_proj.py` | `vir.proj`: rd, pd and dd projections (parallel and fan) against exact sinograms; the sinogram layout; adjointness |
| `vir_recon.py` | `vir.recon`: ramp filter and windows, parallel and fan FBP (with the field of view), SIRT convergence |
| `vir_sino.py` | `vir.sino`: rotation-axis jitter and its correction, calibration by conjugate views, helical to axial resampling |
| `vir_image.py` | `vir.image`: for simulated impulses, Gaussian fits, FWHM and ellipse fits, MTF; polar resampling, ring removal, masks; for real noisy data, feature fits with a background, noise correlation and the extra blur between two volumes with honest errors |
| `xcompy_attenuation.py` | `xcompy`: attenuation and its parts against NIST values, the iodine K edge, beam hardening and its corrections |
| `xcompy_spectrum.py` | `xcompy.Spectrum`: a shipped spectrum, filtered with aluminium |
| `vt_plotting.py` | `vt`: the x-across, y-up image convention against matplotlib's `imshow`; plots and image files (PNG, GIF, TIFF) read back |
| `vos_paths.py` | `vos.native_path`: paths from macOS, Windows, Linux and Box translated for this machine (prints; no figure) |
| `vos_params.py` | `vos.params`: options from the command line and `--config` JSON files (which wins over which), a typo stopped with a hint, `config_used.json` repeating the run, a pipeline section over its defaults (prints; no figure) |
| `vos_files.py` | `vos`: the path rules (natural-order search, helpful missing-path errors), a JSON round trip with numpy values, an STL mesh written, read back and voxelised by `vir.phantoms.voxelize_mesh` |
| `vlab_resolution.py` | `vlab.resolution.compare_resolution`: the resolution comparison of `vt_resolution.py` in one call, graphs and JSON included |
| `vt_resolution.py` | the resolution workflow on three noisy volumes of one particle: `vir.image.resolution` fits and pairs, `vt.resolution` graphs, `vos.write_json`; checks the added blur is found and a shift adds none |

### Adding an example

Copy the pattern of any example: create `Example(sys.argv[1:])` from
`examples/_example.py`, draw with `vt.plot_image(..., ax=ax)` where there
are images, call `EX.check(name, ok)` for each fact the figure shows, save
with `EX.save(fig, "name.png")` and end with `sys.exit(EX.finish())`.
`run_examples.py` runs every `examples/*.py` that does not start with an
underscore.

Scripts that produce results for a project belong in that project, not
here; vlab holds reusable analyses they can call.
