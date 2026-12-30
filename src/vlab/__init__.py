"""
vlab: analyses that combine vir (numbers), vt (graphs) and vos (files)
into results a project script asks for in one call.

The other packages never import vlab, and vlab never holds a calculation
of its own: each step is a tested function in vir, vt or vos, so vlab
functions stay short. Project scripts load their data, call a vlab
function and keep its results.

Modules
-------
resolution   compare_resolution, format_report: fit one feature in
             several images, compare their blur, write graphs and JSON
"""

import importlib

_MODULES = ("resolution",)
__all__ = list(_MODULES)


def __getattr__(name):
    if name in _MODULES:
        return importlib.import_module(f"vlab.{name}")
    raise AttributeError(f"module 'vlab' has no attribute {name!r}")
