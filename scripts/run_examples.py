"""
Run every example in scripts/examples and report which pass.

Each example draws figures and checks the numbers behind them, exiting
with status 1 when a check fails. This runner is not part of pytest: run
it by hand after changing the libraries, and look at the figures.

    python run_examples.py [OUT_DIR]

Figures go to OUT_DIR (default: ./figures), one folder per example. The
examples run with the non-interactive matplotlib backend, so no windows
open; run an example on its own with --show to see its figures.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parent/"examples"


def main(argv):
    out_root = Path(argv[0]) if argv else Path("figures")
    env = dict(os.environ, MPLBACKEND="Agg")
    results = []
    # files starting with "_" are shared helpers, not examples
    for script in sorted(p for p in EXAMPLES.glob("*.py")
                         if not p.name.startswith("_")):
        print(f"=== {script.name}")
        t0 = time.perf_counter()
        run = subprocess.run([sys.executable, str(script),
                              str(out_root/script.stem)], env=env)
        results.append((script.name, run.returncode == 0,
                        time.perf_counter() - t0))

    print("\nSummary")
    for name, ok, sec in results:
        print(("  ok    " if ok else "  FAIL  ") + f"{name:<28} {sec:5.1f} s")
    n_fail = sum(not ok for _, ok, _ in results)
    print(f"{len(results)} examples, {n_fail} failed; figures in {out_root}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
