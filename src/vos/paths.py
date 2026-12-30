"""
Paths that work on macOS, Windows and Linux, and the rules for finding,
checking and creating files and folders.

Variables
---------
    path        str or Path   path as written, with / or \\ separators
    box         bool          path is relative to the Box folder
    parts       tuple of str  the path split into components
    folder      str or Path   folder to search, check or create
    pattern     str           glob pattern, e.g. "*.tif"

Conventions
-----------
A path component named "Box", "Box-Box" or "Box Sync" (any case) marks
the Box cloud folder: everything after it is placed under this machine's
Box folder, wherever that is.

The rules every vir, vt, vos and vlab function follows, and scripts
should too:

- **Paths written elsewhere** (scripts, notebooks, JSON files) are stored
  as written and turned into this machine's path with native_path.
- **Reading:** check inputs with require_file or require_dir. A missing
  path raises FileNotFoundError naming the path, what was expected (file
  or folder) and the deepest part of it that does exist, so a typo is
  easy to spot.
- **Writing:** a writer creates the folder it writes into
  (ensure_parent); an output folder is created with ensure_dir. Existing
  folders are fine; an existing file in the way is an error. Writers add
  a missing suffix with with_suffix and return the Path written.
- **Searching:** find_files and find_dirs list files or folders only,
  sorted naturally (img2 before img10), leaving out hidden names
  (starting with "."). An empty result is a list, not an error: check
  its length where something is required.
"""

import re
from functools import lru_cache
from pathlib import Path, PurePosixPath, PureWindowsPath

BOX_NAMES = frozenset({"box", "box-box", "box sync"})


@lru_cache(maxsize=1)
def box_root():
    """
    Return this machine's Box folder, or None if there is none.

    Looks in the home folder for ``Box`` (Windows, Linux),
    ``Library/CloudStorage/Box-Box`` (macOS) and ``Box Sync`` (older
    installs), in that order. The result is cached after the first call.

    Returns
    -------
    root : Path or None
    """
    home = Path.home()
    for root in (home / "Box",
                 home / "Library" / "CloudStorage" / "Box-Box",
                 home / "Box Sync"):
        if root.exists():
            return root
    return None


def native_path(path, box=False):
    """
    Return a path as it should be written on this machine.

    Parameters
    ----------
    path : str or Path
        Path as written on any machine, with / or \\ separators. Handled
        forms, in order:

        - containing a Box folder (``.../Box/project/x``): placed under
          this machine's Box folder;
        - relative, with ``box=True``: placed under the Box folder;
        - ``~/...``: the home folder;
        - ``/home/<user>/...`` or ``/Users/<user>/...``: the home folder;
        - ``C:\\Users\\<user>\\...``: the home folder;
        - any other absolute path: unchanged;
        - any other relative path: unchanged, with native separators.
    box : bool, optional
        If True, a relative path is relative to the Box folder. Default is
        False.

    Returns
    -------
    native : Path

    Raises
    ------
    ValueError
        If path is empty.
    FileNotFoundError
        If the path needs the Box folder and this machine has none.
    """
    text = str(path)
    if not text:
        raise ValueError("path: empty")
    posix = PurePosixPath(text.replace("\\", "/"))
    parts = posix.parts

    # A Box folder anywhere in the path: keep what follows it
    i_box = next((i for i, part in enumerate(parts)
                  if part.lower() in BOX_NAMES), None)
    if i_box is not None or box:
        root = box_root()
        if root is None:
            raise FileNotFoundError("no Box folder found on this machine")
        rest = parts[i_box + 1:] if i_box is not None else parts
        return root.joinpath(*rest)

    if parts[0].startswith("~"):
        return Path(*parts).expanduser()

    # /home/<user>/... (Linux) or /Users/<user>/... (macOS)
    if len(parts) >= 3 and parts[0] == "/" and parts[1] in ("home", "Users"):
        return Path.home().joinpath(*parts[3:])

    # C:\Users\<user>\...
    win = PureWindowsPath(text)
    if win.drive and len(win.parts) >= 3 and win.parts[1].lower() == "users":
        return Path.home().joinpath(*win.parts[3:])

    # Other absolute paths are left alone; relative ones get native separators
    if posix.is_absolute() or win.anchor:
        return Path(text)
    return Path(*parts)


# ----------------------------------------------------------------------------
# Finding, checking and creating files and folders
# ----------------------------------------------------------------------------
def _nearest_existing(path):
    """Return the deepest existing ancestor of path (or None)."""
    for parent in (path, *path.parents):
        if parent.exists():
            return parent
    return None


def _missing(path, kind):
    """Return a FileNotFoundError for a missing file or folder."""
    near = _nearest_existing(path.absolute())
    hint = f"; nearest existing folder: {near}" if near is not None else ""
    return FileNotFoundError(f"{kind} not found: {path}{hint}")


def require_file(path):
    """
    Return path as a Path if it is an existing file.

    Parameters
    ----------
    path : str or Path
        File.

    Returns
    -------
    Path

    Raises
    ------
    FileNotFoundError
        If it does not exist, or is a folder; the message names the
        deepest part of the path that exists.
    """
    path = Path(path)
    if path.is_file():
        return path
    if path.is_dir():
        raise FileNotFoundError(f"expected a file, found a folder: {path}")
    raise _missing(path, "file")


def require_dir(path):
    """
    Return path as a Path if it is an existing folder.

    Parameters
    ----------
    path : str or Path
        Folder.

    Returns
    -------
    Path

    Raises
    ------
    FileNotFoundError
        If it does not exist, or is a file; the message names the deepest
        part of the path that exists.
    """
    path = Path(path)
    if path.is_dir():
        return path
    if path.exists():
        raise FileNotFoundError(f"expected a folder, found a file: {path}")
    raise _missing(path, "folder")


def ensure_dir(path):
    """
    Return a folder as a Path, creating it and its parents if needed.

    Parameters
    ----------
    path : str or Path
        Folder.

    Returns
    -------
    Path

    Raises
    ------
    FileExistsError
        If a file is in the way.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_parent(path):
    """
    Return a file path as a Path, creating the folder it goes in.

    Parameters
    ----------
    path : str or Path
        File to be written.

    Returns
    -------
    Path
    """
    path = Path(path)
    ensure_dir(path.parent)
    return path


def with_suffix(path, suffix):
    """
    Return path as a Path, with suffix added if it has none.

    Parameters
    ----------
    path : str or Path
        File.
    suffix : str
        Suffix with its dot, e.g. ".png".

    Returns
    -------
    Path
    """
    path = Path(path)
    return path if path.suffix else path.with_suffix(suffix)


def natural_key(name):
    """
    Return a sort key that orders numbers inside names by value
    (img2 before img10), case-insensitively.

    Parameters
    ----------
    name : str or Path
        Name (for a Path, its name is used).

    Returns
    -------
    tuple
    """
    name = name.name if isinstance(name, Path) else str(name)
    return tuple((0, int(t), "") if t.isdigit() else (1, 0, t.lower())
                 for t in re.split(r"(\d+)", name) if t)


def _find(folder, pattern, recursive, hidden, want):
    folder = require_dir(folder)
    found = folder.rglob(pattern) if recursive else folder.glob(pattern)
    out = [p for p in found if want(p)
           and (hidden or not any(part.startswith(".")
                                  for part in p.relative_to(folder).parts))]
    return sorted(out, key=lambda p: tuple(natural_key(part) for part in
                                           p.relative_to(folder).parts))


def find_files(folder, pattern="*", recursive=False, hidden=False):
    """
    Return the files in a folder that match a pattern, sorted naturally.

    Parameters
    ----------
    folder : str or Path
        Folder to search; it must exist.
    pattern : str, optional
        Glob pattern, e.g. "*.tif" or "proj_*". Default is "*".
    recursive : bool, optional
        Search sub-folders too. Default is False.
    hidden : bool, optional
        Include names starting with "." (and anything inside hidden
        folders). Default is False.

    Returns
    -------
    list of Path
        Files only, ordered by natural_key of each path component; empty
        if none match.

    Raises
    ------
    FileNotFoundError
        If folder is not an existing folder.
    """
    return _find(folder, pattern, recursive, hidden, Path.is_file)


def find_dirs(folder, pattern="*", recursive=False, hidden=False):
    """
    Return the sub-folders of a folder that match a pattern, sorted
    naturally. Arguments, returns and errors as in find_files, with
    folders instead of files.
    """
    return _find(folder, pattern, recursive, hidden, Path.is_dir)
