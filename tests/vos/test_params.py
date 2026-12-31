"""vos.params: JSON parameter files, options from them, and records."""

import argparse
import json
from pathlib import Path

import numpy as np
import pytest

import vos


def write(folder, params, name="in.json"):
    path = folder/name
    path.write_text(params if isinstance(params, str) else
                    json.dumps(params), encoding="utf-8")
    return path


# ---- files with sections ---------------------------------------------------
def test_files_merge_left_to_right_then_sets(tmp_path):
    a = write(tmp_path, {"_c": 1, "s": {"x": 1, "d": {"p": 1, "_n": 0,
                                                      "q": 2}}}, "a.json")
    b = write(tmp_path, {"s": {"d": {"q": 3}}, "t": {"y": [1]}}, "b.json")
    cfg = vos.load_params(a, b, sets=["t.y=[4, 5]", "s.d.r=text"])
    assert cfg == {"s": {"x": 1, "d": {"p": 1, "q": 3, "r": "text"}},
                   "t": {"y": [4, 5]}}
    for bad in ("x=1", "s.x"):
        with pytest.raises(ValueError, match="section.name=value"):
            vos.parse_set(bad)


def test_section_over_defaults():
    defaults = {"x": 0, "d": {"p": 0, "q": 0}, "n": None}
    cfg = {"s": {"d": {"q": 5}}}
    out = vos.section_params(cfg, "s", defaults)
    assert out == {"x": 0, "d": {"p": 0, "q": 5}, "n": None}
    assert cfg["s"] is out and defaults["d"]["q"] == 0
    assert vos.section_params(cfg, "missing", defaults) == defaults
    for kind in (ValueError, KeyError, vos.UnknownParamError):
        with pytest.raises(kind, match="unknown key.*'y'"):
            vos.section_params({"s": {"y": 1}}, "s", defaults)
    try:
        vos.section_params({"s": {"y": 1}}, "s", defaults)
    except ValueError as err:
        assert str(err).startswith("unknown key")      # no KeyError quotes
    assert vos.section_params({"s": {"y": 1}}, "s", {}, strict=False)["y"] == 1


# ---- command-line options --------------------------------------------------
def make_parser():
    parser = argparse.ArgumentParser(prog="study")
    parser.add_argument("--nv", type=int, default=32)
    parser.add_argument("--travel", type=float, nargs="+", default=[16.0])
    parser.add_argument("--size", type=int, nargs=2, default=[4, 4])
    parser.add_argument("--interp", choices=["linear", "cubic"],
                        default="linear")
    parser.add_argument("--tiff", action="store_true")
    parser.add_argument("--out", type=Path)
    group = parser.add_argument_group("materials", "what it is made of")
    group.add_argument("--insert", default="bone")
    group.add_argument("--insert-density", type=float)
    group.add_argument("--energy", type=float, default=70.0)
    return parser


def parse(tmp_path, params, *argv):
    path = write(tmp_path, params)
    return vos.parse_params(make_parser(), "study",
                            ["--config", str(path), *argv])[0]


def test_without_files_nothing_changes():
    args, params = vos.parse_params(make_parser(), "study",
                                    ["--nv", "8", "--tiff"])
    ref = make_parser().parse_args(["--nv", "8", "--tiff"])
    assert args.config == []
    del args.config
    assert args == ref
    assert list(params) == ["study", "materials"]
    assert params["materials"] == {"insert": "bone", "insert_density": None,
                                   "energy": 70.0}


def test_command_line_then_files_then_defaults(tmp_path):
    a = write(tmp_path, {"materials": {"energy": 20, "insert": "Al"},
                         "study": {"nv": 64}}, "a.json")
    b = write(tmp_path, {"materials": {"energy": 30}}, "b.json")
    args, _ = vos.parse_params(make_parser(), "study",
                               ["--config", str(a), str(b), "--nv", "8"])
    assert (args.energy, args.insert, args.nv) == (30.0, "Al", 8)
    assert args.interp == "linear" and args.config == [a, b]


def test_values_of_every_kind(tmp_path):
    args = parse(tmp_path, {
        "_note": "ignored", "study": {
            "_note": "ignored", "travel": [15.5, 16], "size": [1, 2],
            "tiff": True, "interp": "cubic", "out": "a\\b/c"},
        "materials": {"insert-density": 3.16}})
    assert args.travel == [15.5, 16.0] and args.size == [1, 2]
    assert args.insert_density == 3.16 and args.tiff is True
    assert args.out == Path("a", "b", "c")
    assert parse(tmp_path, {"study": {"travel": 8}}).travel == [8.0]


@pytest.mark.parametrize("params, message", [
    ({"materials": {"enrgy": 20}}, "did you mean 'energy'"),
    ({"study": {"energy": 20}}, "it belongs in section 'materials'"),
    ({"study": {"zzz": 1}}, "unknown name 'zzz' in section 'study'; valid"),
    ({"energy": 20}, '{"materials": {"energy": ...}}'),
    ({"study": 3}, "section 'study': expected an object"),
    ({"study": {"nv": 2.5}}, "study.nv: expected int, got 2.5"),
    ({"materials": {"energy": "high"}}, "expected float"),
    ({"materials": {"energy": True}}, "single value"),
    ({"materials": {"energy": None}}, "null"),
    ({"study": {"interp": "sinc"}}, "must be one of linear, cubic"),
    ({"study": {"tiff": 1}}, "true or false"),
    ({"study": {"size": [1]}}, "expected 2 values"),
    ({"study": {"travel": []}}, "at least one"),
    ({"materials": {"insert-density": 1, "insert_density": 2}}, "twice"),
    ([1, 2], "expected an object"), ("{bad", "Expecting")])
def test_bad_files_are_explained(tmp_path, capsys, params, message):
    with pytest.raises(SystemExit):
        parse(tmp_path, params)
    assert message in capsys.readouterr().err


def test_sections_of_other_scripts_are_noted(tmp_path):
    with pytest.warns(UserWarning, match="does not read section.s. other"):
        parse(tmp_path, {"other": {"x": 1}, "study": {"nv": 4}})


def test_missing_file_and_abbreviation(tmp_path, capsys):
    for argv, text in ((["--config", str(tmp_path/"no.json")],
                        "file not found"), (["--conf", "x.json"], "in full")):
        with pytest.raises(SystemExit):
            vos.parse_params(make_parser(), "study", argv)
        assert text in capsys.readouterr().err


def test_required_options_may_be_in_a_file(tmp_path):
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--n", type=int, required=True)
    path = write(tmp_path, {"s": {"folder": "scan", "n": 3}})
    args, _ = vos.parse_params(parser, "s", ["--config", str(path)])
    assert (args.folder, args.n) == ("scan", 3)


# ---- records ---------------------------------------------------------------
def test_record_repeats_the_run(tmp_path):
    argv = ["--energy", "20", "--travel", "8", "7.5", "--out", "x/y"]
    args, params = vos.parse_params(make_parser(), "study", argv)
    args.travel.append(1.0)                         # does not reach params
    path = vos.write_params(params, tmp_path/"res", info={"mu": 0.5},
                            packages=["numpy", "nope"])
    assert path == tmp_path/"res"/"config_used.json"
    again, params_2 = vos.parse_params(make_parser(), "study",
                                       ["--config", str(path)])
    assert params_2 == params and again.travel == [8.0, 7.5]
    run = vos.read_json(path)["_provenance"]
    assert run["mu"] == 0.5 and run["nope"] is None
    assert run["numpy"] == np.__version__


def test_records_of_different_runs_are_kept(tmp_path):
    def run(energy, **kw):
        return vos.write_params({"s": {"e": energy, "p": Path("a")}},
                                tmp_path, **kw).name
    assert run(1) == "config_used.json"
    assert run(2) == "config_used_2.json"
    assert run(3) == "config_used_3.json"
    assert run(2) == "config_used_2.json"           # the same again
    assert run(4, keep=False) == "config_used.json"


def test_json_layout_keeps_arrays_on_one_line(tmp_path):
    obj = {"a": np.arange(3), "b": [[1, 1], [0, 2]], "c": {}, "d": [],
           "e": [{"x": 1.5}], "f": {"g": None}}
    path = vos.write_json(obj, tmp_path/"x.json")
    assert path.read_text(encoding="utf-8") == (
        '{\n  "a": [0, 1, 2],\n  "b": [[1, 1], [0, 2]],\n  "c": {},\n'
        '  "d": [],\n  "e": [\n    {\n      "x": 1.5\n    }\n  ],\n'
        '  "f": {\n    "g": null\n  }\n}\n')


def test_as_json_is_what_reads_back(tmp_path):
    obj = {"a": np.arange(3), "b": np.float32(1.5), "p": Path("x")/"y",
           "t": (1, 2)}
    plain = vos.as_json(obj)
    assert plain == {"a": [0, 1, 2], "b": 1.5, "p": str(Path("x")/"y"),
                     "t": [1, 2]}
    assert vos.read_json(vos.write_json(obj, tmp_path/"o.json")) == plain


def test_parse_params_adds_config_once():
    parser = make_parser()
    vos.parse_params(parser, "study", [])
    with pytest.raises(argparse.ArgumentError):
        vos.parse_params(parser, "study", [])
