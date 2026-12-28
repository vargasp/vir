"""
Sinogram processing. Call as vir.sino.<module>.<function>, e.g.
vir.sino.rotation.fit_cog_sine; modules load the first time they are used.

Modules
-------
rotation     centre of gravity, rotation centre (sine fit or opposed
             views), wobble estimation, air normalisation,
             rotation-axis correction
calibration  misaligned parallel-beam forward model and corrections for
             rotation-axis shift and tilt, precession and detector tilt;
             conjugate-pair resampling and cost functions
helical      resampling between axial and helical sinograms
stripes      pixel noise, stripe profile and stripe level

Sinograms are (na, nu) or (na, nv, nu): view, detector row, detector
column (the order of vir.proj).
"""

import importlib

_MODULES = ("rotation", "calibration", "helical", "stripes")

__all__ = list(_MODULES)


def __getattr__(name):
    """Load a module of vir.sino the first time it is used."""
    if name in _MODULES:
        return importlib.import_module(f"vir.sino.{name}")
    raise AttributeError(f"module 'vir.sino' has no attribute {name!r}")


def __dir__():
    """List the modules, loaded or not."""
    return sorted(set(globals()) | set(_MODULES))
