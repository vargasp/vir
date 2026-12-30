"""
vos: files and paths, so that code and paths written on one machine run on
macOS, Windows and Linux. Every file is read and written here: data files
(JSON parameters and results, STL meshes), image files (TIFF, PNG, GIF, as
stored) and the rules for finding, checking and creating files and folders.
Needs numpy and Pillow; imports no other package of this repository.

Modules
-------
paths    native_path, box_root; require_file, require_dir, ensure_dir,
         ensure_parent, with_suffix, find_files, find_dirs, natural_key
         (the path rules are in its docstring)
files    read_json, write_json, read_stl, write_stl
images   read_tiff, read_tiff_rows, write_tiff, write_png, write_gif
         (arrays as stored; vt.write_png and vt.write_gif add vt's x
         across, y up orientation)

Renamed functions and behaviour changes are listed in MIGRATION.md next to
this file.
"""

from vos.files import read_json, read_stl, write_json, write_stl
from vos.images import (read_tiff, read_tiff_rows, write_gif, write_png,
                        write_tiff)
from vos.paths import (box_root, ensure_dir, ensure_parent, find_dirs,
                       find_files, native_path, natural_key, require_dir,
                       require_file, with_suffix)

__all__ = ["box_root", "native_path", "require_file", "require_dir",
           "ensure_dir", "ensure_parent", "with_suffix", "find_files",
           "find_dirs", "natural_key", "read_json", "write_json",
           "read_stl", "write_stl", "read_tiff", "read_tiff_rows",
           "write_tiff", "write_png", "write_gif"]
