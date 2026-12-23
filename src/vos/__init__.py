"""
vos: operating-system helpers, so that code and paths written on one
machine run on macOS, Windows and Linux. Standard library only.

Modules
-------
paths   native_path, box_root

Renamed functions and behaviour changes are listed in MIGRATION.md next to
this file.
"""

from vos.paths import box_root, native_path

__all__ = ["box_root", "native_path"]
