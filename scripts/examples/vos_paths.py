"""
Example: paths that work on macOS, Windows and Linux with vos.

Run from a shell:

    python vos_paths.py [OUT_DIR] [--show]

It prints how paths written on different machines are translated for this
one, and checks the translations, exiting with status 1 if a check fails.
It draws no figure (OUT_DIR and --show are accepted and ignored, so the
example runner can treat every example alike).

vos.native_path takes a path as it was written anywhere (a home folder on
macOS, a Windows user folder, a Box folder, with / or \\ separators) and
returns the same place on this machine as a pathlib.Path. Store paths in
scripts and notebooks as written, and wrap them in native_path where they
are used.
"""

import sys
from pathlib import Path

import vos
from _example import Example

EX = Example(sys.argv[1:])


def main():
    home = Path.home()
    cases = [
        ("~/data/scan.tif", home/"data"/"scan.tif"),
        ("/Users/alex/data/scan.tif", home/"data"/"scan.tif"),
        ("/home/alex/data/scan.tif", home/"data"/"scan.tif"),
        ("C:\\Users\\alex\\data\\scan.tif", home/"data"/"scan.tif"),
        ("results\\run1\\out.npy", Path("results", "run1", "out.npy")),
        ("results/run1/out.npy", Path("results", "run1", "out.npy")),
        ("/mnt/shared/scan.tif", Path("/mnt/shared/scan.tif")),
    ]
    print(f"this machine's home folder: {home}")
    print(f"this machine's Box folder:  {vos.box_root()}\n")
    width = max(len(c[0]) for c in cases)
    for written, expected in cases:
        native = vos.native_path(written)
        print(f"  {written:<{width}}  ->  {native}")
        EX.check(f"native_path({written!r})", native == expected)

    # Box: everything after the Box folder lands in this machine's Box
    box = vos.box_root()
    written = "/Users/alex/Library/CloudStorage/Box-Box/project/scan.tif"
    if box is None:
        try:
            vos.native_path(written)
            ok = False
        except FileNotFoundError:
            ok = True
        print(f"\n  {written}\n    -> FileNotFoundError (no Box folder "
              "here)")
        EX.check("Box path without a Box folder raises FileNotFoundError",
                 ok)
    else:
        native = vos.native_path(written)
        print(f"\n  {written}\n    -> {native}")
        EX.check("Box path lands in this machine's Box folder",
                 native == box/"project"/"scan.tif")
    try:
        vos.native_path("")
        EX.check("empty path raises ValueError", False)
    except ValueError:
        EX.check("empty path raises ValueError", True)
    EX.check("native_path returns a pathlib.Path",
             isinstance(vos.native_path("a/b"), Path))
    return EX.finish()


if __name__ == "__main__":
    sys.exit(main())
