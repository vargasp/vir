"""
Image analysis. Call as vir.image.<module>.<function>, e.g.
vir.image.masks.circle_mask; modules load the first time they are used.

Modules
-------
masks       circular and spherical masks
psf         Gaussian and Lorentzian models and fits, impulse moments, PSF
            estimation, ellipsoid fit
resolution  FWHM (axes, angles, all directions), profiles, peak location,
            ellipse fit, radial MTF
polar       radius and angle maps, values on a circle, Cartesian <-> polar
            resampling
dering      ring-artefact removal
"""

import importlib

_MODULES = ("masks", "psf", "resolution", "polar", "dering")

__all__ = list(_MODULES)


def __getattr__(name):
    """Load a module of vir.image the first time it is used."""
    if name in _MODULES:
        return importlib.import_module(f"vir.image.{name}")
    raise AttributeError(f"module 'vir.image' has no attribute {name!r}")


def __dir__():
    """List the modules, loaded or not."""
    return sorted(set(globals()) | set(_MODULES))
