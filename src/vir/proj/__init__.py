"""
Projectors: forward and back projection of images, and analytic
sinograms to check them. Call as vir.proj.<module>.<function>, e.g.
vir.proj.dd.dd_fp_par_2d; modules load the first time they are used.

Modules
-------
rd              ray-driven: Amanatides-Woo exact lengths or Joseph
                interpolation (rd_fp_par_2d, rd_bp_cone_3d, ...)
pd              pixel-driven separable footprint (pd_fp_fan_2d, ...)
dd              distance-driven (dd_fp_par_2d, dd_bp_square, ...)
pf              primitives shared by rd, pd and dd (grids, rays,
                overlaps, the numba fallback)
analytic_sino   exact sinograms of circles, ellipses, spheres and convex
                polyhedra (the voxelised shapes are in vir.phantoms)

All projectors share one geometry (see pf): image img[ix, iy(, iz)]
centred on the origin; sinogram (na, nu) or (na, nu, nv); source at
DSO*(cos ang, sin ang, 0); detector u axis (-sin ang, cos ang, 0).

numba is optional. Without it the projectors run as plain Python, which
gives the same numbers but is only practical for small images (tests).
"""

import importlib

_MODULES = ("pf", "rd", "pd", "dd", "analytic_sino")

__all__ = list(_MODULES)


def __getattr__(name):
    """Load a module of vir.proj the first time it is used."""
    if name in _MODULES:
        return importlib.import_module(f"vir.proj.{name}")
    raise AttributeError(f"module 'vir.proj' has no attribute {name!r}")


def __dir__():
    """List the modules, loaded or not."""
    return sorted(set(globals()) | set(_MODULES))
