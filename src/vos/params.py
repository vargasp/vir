"""
Parameters of scripts, in JSON files that several projects share, and a
record of them next to the results.

The files hold one section per step or study, plus shared ones:

    {"_comment": "ignored",
     "materials":   {"insert": "cortical_bone", "energy": 20},
     "pitch_study": {"travel": [15.5, 7.75], "interp": "window"}}

Several files are merged left to right (settings shared by many runs first,
those of one run last). Two ways to use them:

A pipeline whose parameters live in the files (tomo-tools):

    cfg = vos.load_params("beamline.json", "sample.json",
                          sets=["rebin.z_slices=[4000]"])
    p = vos.section_params(cfg, "rebin", DEFAULTS)
    vos.write_params(cfg, out_dir)

A script with command-line options, which may also come from files:

    args, params = vos.parse_params(parser, "pitch_study")
    vos.write_params(params, out_dir)

    python pitch_study.py --energy 20
    python pitch_study.py --config lab.json run3.json --energy 30
    python pitch_study.py --config results/config_used.json

Either way config_used.json holds every value the run used, defaults
included, and is itself a file that repeats the run.

Variables
---------
    cfg, params  dict             {section: {name: value}}
    section      str              name of a step's or study's section
    defaults     dict             {name: value} of one section
    parser       ArgumentParser   a script's options

Conventions
-----------
- **Order:** later files win over earlier ones; the command line wins over
  the files, and the files over the defaults.
- **Unknown names in a section that is read are errors**, so that a typo
  never falls back to a default silently (UnknownParamError in
  section_params, a usage message in parse_params).
- **Names starting with "_"** ("_comment", "_provenance") are ignored.
"""

import argparse
import copy
import difflib
import json
import os
import platform
import sys
import time
import warnings
from importlib import metadata
from pathlib import Path

from vos.files import as_json, read_json, write_json
from vos.paths import ensure_dir, native_path


class UnknownParamError(ValueError, KeyError):
    """A name that a section does not take. A ValueError, as the package
    raises for bad input, and a KeyError, as tomo-tools' config.section
    raised."""

    __str__ = ValueError.__str__                   # no quotes, as ValueError


# ----------------------------------------------------------------------------
# Files with sections
# ----------------------------------------------------------------------------
def strip_comments(params):
    """
    Return parameters without names starting with "_", at every level.

    Parameters
    ----------
    params : dict or other JSON content
        Parameters; anything but a dict is returned as it is.

    Returns
    -------
    dict or other JSON content
    """
    if isinstance(params, dict):
        return {k: strip_comments(v) for k, v in params.items()
                if not str(k).startswith("_")}
    return params


def merge_params(base, new):
    """
    Return base with the values of new, merging nested dicts key by key.

    Parameters
    ----------
    base, new : dict
        Parameters; neither is modified.

    Returns
    -------
    dict
    """
    out = copy.deepcopy(base)
    for key, value in new.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge_params(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def parse_set(item):
    """
    Return the nested dict of a "section.name=value" text.

    Parameters
    ----------
    item : str
        E.g. "rebin.z_slices=[4000]", at any depth ("normalize.flatfield.
        nodes=80"). The value is read as JSON where possible, else as text.

    Returns
    -------
    dict
        E.g. {"rebin": {"z_slices": [4000]}}.

    Raises
    ------
    ValueError
        Without "=" or a section.
    """
    key, sep, value = item.partition("=")
    if not sep or "." not in key:
        raise ValueError(f"expected section.name=value, got {item!r}")
    try:
        value = json.loads(value)
    except json.JSONDecodeError:
        pass
    for part in reversed(key.strip().split(".")):
        value = {part: value}
    return value


def load_params(*files, sets=()):
    """
    Return the parameters of one or more JSON files, merged.

    Parameters
    ----------
    *files : str or Path
        Files, merged left to right.
    sets : sequence of str, optional
        "section.name=value" texts, applied last.

    Returns
    -------
    cfg : dict
        {section: {name: value}}, without "_" names.
    """
    cfg = {}
    for path in files:
        cfg = merge_params(cfg, strip_comments(read_json(path)))
    for item in sets:
        cfg = merge_params(cfg, parse_set(item))
    return cfg


def section_params(cfg, name, defaults, strict=True):
    """
    Return one section merged over its defaults.

    Parameters
    ----------
    cfg : dict
        From load_params. The merged section is stored back in it, so that
        a record written later shows every value used.
    name : str
        Section; it may be missing from cfg.
    defaults : dict
        Every name the section may hold, with its default. A default that
        is a dict is merged with the section's one level deep: deeper dicts
        are replaced whole.
    strict : bool, optional
        Raise for names not in defaults. Default is True.

    Returns
    -------
    dict

    Raises
    ------
    UnknownParamError
        For unknown names, if strict (a ValueError and a KeyError).
    """
    user = cfg.get(name, {}) or {}
    if strict:
        unknown = sorted(set(user) - set(defaults))
        if unknown:
            raise UnknownParamError(f"unknown key(s) in section {name!r}: "
                                    f"{unknown}; valid: {sorted(defaults)}")
    merged = copy.deepcopy(defaults)
    for key, value in user.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **value}
        else:
            merged[key] = copy.deepcopy(value)
    cfg[name] = merged
    return merged


# ----------------------------------------------------------------------------
# Command-line options from files
# ----------------------------------------------------------------------------
def _is_flag(action):
    """Whether an option is on/off (store_true, --x/--no-x)."""
    return (isinstance(action, argparse.BooleanOptionalAction)
            or (action.nargs == 0 and isinstance(action.const, bool)))


def _convert_one(action, value):
    """Return one value converted and checked as on the command line."""
    if isinstance(value, (dict, list, bool)) or value is None:
        raise ValueError(f"expected a single value, got {value!r}")
    if action.type is Path:
        value = native_path(value)
    elif action.type is not None:
        try:
            # From text, as argparse does: int("2.5") is an error
            value = action.type(str(value))
        except (TypeError, ValueError, argparse.ArgumentTypeError):
            kind = getattr(action.type, "__name__", "value")
            raise ValueError(f"expected {kind}, got {value!r}") from None
    else:
        value = str(value)
    if action.choices is not None and value not in action.choices:
        choices = ", ".join(map(str, action.choices))
        raise ValueError(f"must be one of {choices}; got {value!r}")
    return value


def _convert(action, value):
    """Return the value of an option from its JSON value."""
    if value is None:
        if action.default is None:
            return None
        raise ValueError("null is not allowed here")
    if _is_flag(action):
        if not isinstance(value, bool):
            raise ValueError(f"expected true or false, got {value!r}")
        return value
    if action.nargs == 0:                               # e.g. count
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"expected an integer, got {value!r}")
        return value
    if action.nargs in ("+", "*") or isinstance(action.nargs, int):
        values = value if isinstance(value, list) else [value]
        if action.nargs == "+" and not values:
            raise ValueError("expected at least one value")
        if isinstance(action.nargs, int) and len(values) != action.nargs:
            raise ValueError(f"expected {action.nargs} values, got "
                             f"{len(values)}")
        return [_convert_one(action, v) for v in values]
    return _convert_one(action, value)


def _option_sections(parser, section):
    """Return {section: {option name: action}} of a parser."""
    skip = ("help", "config", argparse.SUPPRESS)
    own = (parser._positionals, parser._optionals)
    out = {section: {}}
    for group in parser._action_groups:
        name = section if group in own or not group.title else group.title
        for action in group._group_actions:
            if action.dest not in skip:
                out.setdefault(name, {})[action.dest] = action
    return out


def _file_values(path, sections, main):
    """Return {option: value} of one file, checked against the options, and
    the names of its sections that this script does not read."""
    params = strip_comments(read_json(path))
    if not isinstance(params, dict):
        raise ValueError('expected an object, {"section": {...}, ...}')
    out, unread = {}, []
    for name, values in params.items():
        if name not in sections:
            if not isinstance(values, dict):
                key = name.replace("-", "_")
                home = next((s for s in sections if key in sections[s]), main)
                raise ValueError(f"{name!r} is not in a section; write "
                                 f'{{"{home}": {{"{name}": ...}}}}')
            unread.append(name)
            continue
        if not isinstance(values, dict):
            raise ValueError(f"section {name!r}: expected an object")
        options = sections[name]
        seen = set()
        for key, value in values.items():
            dest = key.replace("-", "_")
            if dest not in options:
                close = difflib.get_close_matches(dest, options, 1)
                home = [s for s in sections if dest in sections[s]]
                hint = (f"it belongs in section {home[0]!r}" if home
                        else f"did you mean {close[0]!r}?" if close
                        else f"valid: {', '.join(sorted(options))}")
                raise ValueError(f"unknown name {key!r} in section {name!r}; "
                                 f"{hint}")
            if dest in seen:
                raise ValueError(f"{name}.{key}: given twice")
            seen.add(dest)
            try:
                out[dest] = _convert(options[dest], value)
            except ValueError as err:
                raise ValueError(f"{name}.{key}: {err}") from None
    return out, unread


def parse_params(parser, section, argv=None):
    """
    Parse a script's options from the command line and from JSON files.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The script's options; --config FILE [FILE ...] is added. Options in
        an argument group with a title are in the section of that name, all
        others in the script's own section.
    section : str
        The script's own section.
    argv : list of str, optional
        Command line. Default is the script's own.

    Returns
    -------
    args : argparse.Namespace
        As from parser.parse_args; args.config is the list of files.
    params : dict
        {section: {name: value}} of every option, for write_params. It is a
        copy: changing args afterwards does not change it.

    Notes
    -----
    Values in files are checked as on the command line (type, choices,
    number of values). Options with several values take a list, flags true
    or false; null is allowed where the default is None. Paths are turned
    into this machine's with native_path. Options marked required may be
    given in a file. A bad file ends the script with a usage message.
    Sections that the script does not read are named in a warning, not
    refused, so that one file can serve several scripts. Sub-commands are not
    supported, and options that exclude each other are only checked on the
    command line.

    The parser is changed (--config is added and the file values become its
    defaults), so call this once per parser. Finding each option's section
    reads argparse's option groups (parser._action_groups), which have no
    public interface; the tests cover it.
    """
    argv = sys.argv[1:] if argv is None else list(argv)
    parser.add_argument("--config", type=Path, nargs="+", metavar="FILE",
                        default=[],
                        help="JSON files with any of these options, merged "
                             "left to right; the command line wins")
    first = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    first.add_argument("--config", type=Path, nargs="+", default=[])
    files = first.parse_known_args(argv)[0].config
    sections = _option_sections(parser, section)
    values = {}
    for path in files:
        try:
            new, unread = _file_values(path, sections, section)
        except (OSError, ValueError) as err:            # incl. bad JSON
            parser.error(f"{path}: {err}")
        values.update(new)
        if unread:
            warnings.warn(f"{path}: this script does not read section(s) "
                          f"{', '.join(unread)}", stacklevel=2)
    parser.set_defaults(**values)
    for action in parser._actions:
        if action.dest in values:
            action.required = False
    args = parser.parse_args(argv)
    if args.config != files:
        parser.error("write --config once and in full")
    params = {name: {dest: copy.deepcopy(getattr(args, dest))
                     for dest in options}
              for name, options in sections.items() if options}
    return args, params


# ----------------------------------------------------------------------------
# Records
# ----------------------------------------------------------------------------
def provenance(packages=("numpy",)):
    """
    Return when, where and with what a run was made.

    Parameters
    ----------
    packages : sequence of str, optional
        Installed packages whose versions to give. Default is numpy.

    Returns
    -------
    dict
        time, host, platform, python, script, command, cwd and the version
        of each package (None if it is not installed).
    """
    out = {"time": time.strftime("%Y-%m-%d %H:%M:%S"),
           "host": platform.node(), "platform": platform.platform(terse=True),
           "python": platform.python_version(),
           "script": Path(sys.argv[0]).name, "command": sys.argv[1:],
           "cwd": os.getcwd()}
    for package in packages:
        try:
            out[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            out[package] = None
    return out


def _same_params(path, params):
    """Whether a file holds these parameters, leaving out "_" names."""
    try:
        return strip_comments(read_json(path)) == params
    except ValueError:
        return False


def write_params(params, out_dir, name="config_used.json",
                 packages=("numpy",), info=None, keep=True):
    """
    Write the parameters of a run next to its results.

    The file repeats the run when it is given as its config. It also holds
    "_provenance" (see provenance), which is ignored on reading.

    Parameters
    ----------
    params : dict
        {section: {name: value}}, from parse_params or load_params and
        section_params.
    out_dir : str or Path
        Results folder, created if needed.
    name : str, optional
        File name. Default is "config_used.json".
    packages : sequence of str, optional
        For provenance.
    info : dict, optional
        More entries for "_provenance", e.g. derived quantities.
    keep : bool, optional
        True (default): a file with other parameters, from an earlier run
        into the same folder, is kept, and config_used_2.json,
        config_used_3.json ... is written. False: it is replaced.

    Returns
    -------
    path : Path
        The file written.
    """
    # As it will read back: paths as text, tuples as lists
    written = as_json(params)
    path = ensure_dir(out_dir)/name
    stem, k = path.stem, 1
    while (keep and path.exists()
           and not _same_params(path, strip_comments(written))):
        k += 1
        path = path.with_name(f"{stem}_{k}{path.suffix}")
    record = {**written, "_provenance": {**provenance(packages),
                                         **(info or {})}}
    return write_json(record, path)
