"""
Shared plumbing for the example scripts: command-line arguments, checks,
saving figures and the exit status. Not an example itself (run_examples.py
skips files starting with an underscore).

Every example is run the same way:

    python <example>.py [OUT_DIR] [--show]

and follows the same pattern:

    ex = Example(sys.argv[1:])
    ...                                   # compute, draw
    ex.check("what the figure shows", ok)
    ex.save(fig, "name.png")
    sys.exit(ex.finish())
"""

from pathlib import Path

import matplotlib.pyplot as plt


class Example:
    """
    Arguments, checks and figures of one example script.

    Parameters
    ----------
    argv : list of str
        Command-line arguments: an optional output folder (default
        ./figures) and an optional --show to show the figures on screen.
    """

    def __init__(self, argv):
        self.show = "--show" in argv
        args = [a for a in argv if a != "--show"]
        self.out_dir = Path(args[0]) if args else Path("figures")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.failed = []

    def check(self, name, ok):
        """Print one check's result and remember it if it failed."""
        ok = bool(ok)
        print(("ok   " if ok else "FAIL ") + name)
        if not ok:
            self.failed.append(name)
        return ok

    def save(self, fig, name, dpi=120):
        """Save a figure to the output folder; close it unless --show."""
        path = self.out_dir/name
        fig.savefig(path, dpi=dpi)
        print(f"     wrote {path}")
        if not self.show:
            plt.close(fig)
        return path

    def finish(self):
        """Show the figures if asked; return the exit status (1 = failed)."""
        if self.show:
            plt.show()
        if self.failed:
            print(f"{len(self.failed)} check(s) failed")
            return 1
        print("all checks passed")
        return 0
