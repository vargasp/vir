# vos migration notes

Every change made to vos in the 2026 reset. vos has two flat modules,
`vos.paths` and `vos.files`; every function is also available as
`vos.<name>`.

| Old | New | Arguments |
| --- | --- | --- |
| `native_path(fname, box_root=False)` | `native_path(path, box=False)` | `fname` -> `path`; `box_root` -> `box` |
| `find_box_root()` | `box_root()` | cached after the first call |
| `BOX_ROOT` (module constant) | `box_root()` | |

## Behaviour changes

- **Returns a `Path`, not a `str`.** Code that adds strings to the result
  (`native_path(p) + "/x"`) must use `/` or `str()` instead.
- **No work at import:** the Box folder was searched when vos was imported;
  `box_root()` now searches on first use.
- **No debug output:** `native_path(..., box_root=True)` printed two lines.
- **Absolute paths outside the home folder are returned unchanged.**
  `D:\data\x` used to come back as the drive-relative `D:data\x` on Windows.
- **Clear errors:** an empty path raises `ValueError`; a Box path on a
  machine without a Box folder raises `FileNotFoundError` (it used to raise
  `AttributeError` unless Box was the first component).
- **`~user/...` paths** are expanded by `Path.expanduser`, as before.

## New: data files (`vos.files`)

vos now reads and writes data files, so vir never touches disk and vt only
handles images. It needs numpy for this.

| Function | Notes |
| --- | --- |
| `read_json(path)`, `write_json(obj, path, indent=2)` | numpy arrays and scalars, paths and sets are converted on writing; the write is atomic (temporary file, then replace); the folder is created |
| `read_stl(path, scale=1.0)` | was `vir.phantoms.read_stl`; ASCII or binary; returns `(n_tri, 3, 3)` float64 |
| `write_stl(tri, path, binary=True, name="vos")` | binary or ASCII; normals from the vertex order |

## New: image files (`vos.images`), moved from vt

| Function | Notes |
| --- | --- |
| `read_tiff`, `read_tiff_rows`, `write_tiff` | moved from `vt.files`, unchanged; `vt.read_tiff` etc. are the same functions |
| `write_png(img, path, vmin, vmax)`, `write_gif(imgs, path, fps, vmin, vmax)` | write arrays **as stored**, row 0 at the top. `vt.write_png` and `vt.write_gif` keep taking `img[ix, iy]` and showing x across, y up |

Every vos writer now creates the folder it writes into.

## New: path rules (`vos.paths`)

The rules for finding, checking and creating files and folders are in the
`vos.paths` docstring; vir, vt, vos and vlab follow them.

| Function | Does |
| --- | --- |
| `require_file(path)`, `require_dir(path)` | return the Path if it exists as a file / folder; otherwise FileNotFoundError naming the deepest existing part of the path |
| `ensure_dir(path)`, `ensure_parent(path)` | create a folder (and parents), or the folder a file goes in; existing folders are fine |
| `with_suffix(path, suffix)` | add a suffix when there is none |
| `find_files(folder, pattern, recursive, hidden)`, `find_dirs(...)` | files or folders only, natural order (img2 before img10), hidden names left out |
| `natural_key(name)` | the sort key they use |

## New: parameter files (`vos.params`)

JSON files with one section per step or study, merged left to right, and a
record of every value used next to the results. The format and the first five
functions come from tomo-tools (`libraries/config.py`).

| Function | tomo-tools name | Does |
| --- | --- | --- |
| `load_params(*files, sets=())` | `config.load` | merge files, then `section.name=value` texts |
| `section_params(cfg, name, defaults, strict=True)` | `config.section` | one section over its defaults; unknown names are errors |
| `merge_params(base, new)` | `config.deep_merge` | nested merge |
| `parse_set(item)` | `config.parse_set` | one `section.name=value` text |
| `strip_comments(params)` | `config._strip` | drop names starting with `_` |
| `provenance(packages)` | `config.provenance` | time, host, versions; now also the script, command line and platform |
| `parse_params(parser, section)` | | options of an argparse script from the command line and `--config FILE ...`; option groups with a title are sections of their own |
| `write_params(params, out_dir, ...)` | `Project.record` | write `config_used.json`, which is itself a valid file |

`write_json` now keeps arrays of numbers on one line, as tomo-tools did; the
content is the same.

Differences from tomo-tools' `config.py`:

- `section_params` raises `vos.UnknownParamError` for unknown names. It is a
  `ValueError`, as the package raises for bad input, and a `KeyError`, so
  `except KeyError` and `pytest.raises(KeyError)` in tomo-tools still work.
  Its message has no extra quotes.
- `parse_params` names a section the script does not read with
  `warnings.warn` (a `UserWarning`), not a printed note.
- `parse_params` adds `--config` to the parser, so call it once per parser.
- New `as_json(obj)`: obj as it reads back from a JSON file (arrays as
  lists, paths as text, tuples as lists), the conversion `write_params`
  uses to compare records.
