"""
Example: script parameters with vos.params: options from the command line
and from JSON files, the record next to the results, and a pipeline's
sections over their defaults.

Run from a shell:

    python vos_params.py [OUT_DIR] [--show]

It writes lab.json, run.json and a run folder with config_used.json to
OUT_DIR (default: ./figures), prints each step and checks that the order
is command line > later file > earlier file > defaults, that a typo is an
error, and that config_used.json repeats the run. No figure.
"""

import argparse
import contextlib
import io
import sys

import vos
from _example import Example

EX = Example(sys.argv[1:])


def make_parser():
    """The options of a small study script."""
    parser = argparse.ArgumentParser(prog="study")
    parser.add_argument("--energy", type=float, default=20.0)
    parser.add_argument("--pitch", type=float, nargs="+", default=[1.0])
    parser.add_argument("--smooth", action=argparse.BooleanOptionalAction,
                        default=False)
    mat = parser.add_argument_group("materials")   # its own section
    mat.add_argument("--insert", default="water",
                     choices=["water", "cortical_bone"])
    return parser


def main():
    out = EX.out_dir
    lab = vos.write_json({"_comment": "shared by every run",
                          "study": {"energy": 25, "pitch": [1, 0.875]},
                          "materials": {"insert": "cortical_bone"}},
                         out/"lab.json")
    run = vos.write_json({"study": {"energy": 30}}, out/"run.json")

    # 1. Options: defaults < lab.json < run.json < command line
    argv = ["--config", str(lab), str(run), "--smooth"]
    args, params = vos.parse_params(make_parser(), "study", argv)
    print("study", " ".join(argv))
    for section, values in params.items():
        print(f"  {section}: {values}")
    EX.check("later file wins (energy 30 from run.json)", args.energy == 30)
    EX.check("earlier file kept where not overridden (pitch from lab.json)",
             args.pitch == [1.0, 0.875])
    EX.check("command line wins (--smooth)", args.smooth is True)
    EX.check("option group is its own section (materials.insert)",
             params["materials"] == {"insert": "cortical_bone"})

    # 2. The record repeats the run
    path = vos.write_params(params, out/"run1")
    again = vos.parse_params(make_parser(), "study",
                             ["--config", str(path)])[1]
    print(f"\n  wrote {path}")
    EX.check("config_used.json gives the same parameters", again == params)
    EX.check("config_used.json holds _provenance (ignored on reading)",
             "_provenance" in vos.read_json(path))

    # 3. A typo is an error, with a hint
    bad = vos.write_json({"study": {"enrgy": 30}}, out/"typo.json")
    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.suppress(SystemExit):
        vos.parse_params(make_parser(), "study", ["--config", str(bad)])
    message = err.getvalue().strip().splitlines()[-1]
    print(f"\n  typo.json -> {message}")
    EX.check("unknown name stops the script and suggests 'energy'",
             "did you mean 'energy'" in message)

    # 4. A pipeline: sections over their defaults
    cfg = vos.load_params(lab, sets=["rebin.z_slices=[4000]"])
    rebin = vos.section_params(cfg, "rebin", {"z_slices": None, "order": 1})
    print(f"\n  rebin section: {rebin}")
    EX.check("section over defaults (z_slices from sets, order default)",
             rebin == {"z_slices": [4000], "order": 1})
    try:
        vos.section_params({"rebin": {"oder": 2}}, "rebin", {"order": 1})
        EX.check("unknown name in a section raises", False)
    except ValueError as exc:
        print(f"  {exc}")
        EX.check("unknown name in a section raises", True)
    return EX.finish()


if __name__ == "__main__":
    sys.exit(main())
