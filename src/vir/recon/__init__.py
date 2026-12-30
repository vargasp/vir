"""
Reconstruction. Call as vir.recon.<module>.<function>, e.g.
vir.recon.fbp.fbp_par_2d; modules load the first time they are used.

Modules
-------
filtration  ramp filters, windows and sinogram filtering
fbp         filtered back projection: parallel and fan beam (flat or
            curved detector), and FDK cone beam
sirt        SIRT with any forward and back projector pair
wls         weighted least squares (separable surrogate) with bounds, a
            mask and a proximal step; Poisson linearisation of counts
tv          total variation, its proximal operator (TV denoising) and
            make_prox, the warm-started step for sirt and wls
"""

import importlib

_MODULES = ("filtration", "fbp", "sirt", "wls", "tv")

__all__ = list(_MODULES)


def __getattr__(name):
    """Load a module of vir.recon the first time it is used."""
    if name in _MODULES:
        return importlib.import_module(f"vir.recon.{name}")
    raise AttributeError(f"module 'vir.recon' has no attribute {name!r}")


def __dir__():
    """List the modules, loaded or not."""
    return sorted(set(globals()) | set(_MODULES))
