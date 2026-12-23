# vos migration notes

Every change made to vos in the 2026 reset. vos is one flat module,
`vos.paths`; both names are also available as `vos.<name>`.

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
