"""
Paths that work on macOS, Windows and Linux: translate a path written on
one machine (a home folder, a Box folder, a Windows user folder) into the
same place on this machine.

Variables
---------
    path        str or Path   path as written, with / or \\ separators
    box         bool          path is relative to the Box folder
    parts       tuple of str  the path split into components

Conventions
-----------
A path component named "Box", "Box-Box" or "Box Sync" (any case) marks
the Box cloud folder: everything after it is placed under this machine's
Box folder, wherever that is.
"""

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
