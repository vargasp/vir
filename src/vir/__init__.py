"""
vir: geometry, scan geometry, projectors, reconstruction, and sinogram and
image analysis for tomographic imaging.

vir computes on arrays in memory; it never reads or writes files and never
plots (vt does both).

Calling
-------
    vir.rebin(...)                       core functions, at the top level
    vir.analytic_geom.points_from_grid   flat modules
    vir.proj.dd.dd_fp_par_2d             modules inside a folder

A plain ``import vir`` is enough for all three: modules and folders load
the first time they are used, so ``import vir`` itself stays fast and
needs only numpy.

Modules
-------
core            array utilities, sampling and fits (exported at the top
                level)
analytic_geom   analytic shapes: intersections, solid angles, etendue
coords          Cartesian, polar and spherical coordinates
affine          affine transformations and resampling
acq             scan geometry: Grid, Detector, Scan, ray end points
proj/           projectors: rd, pd, dd, shared primitives pf, and
                analytic sinograms
recon/          reconstruction: filtration, FBP and FDK, SIRT
sino/           sinogram processing: rotation centre and wobble,
                misalignment calibration, helical resampling
phantoms        voxelised circles and spheres, sphere tables
image/          image analysis: masks, PSF, resolution (FWHM, MTF), polar
                resampling, ring removal

Renamed modules, functions and arguments, and behaviour changes, are listed
in MIGRATION.md next to this file.
"""

import importlib

__version__ = "0.2.0"          # keep equal to pyproject.toml

from vir.core import (as_vector, boundspace, censpace, fit_vee,
                      huber_lstsq, parabola_vertex, polyfit2d, rebin,
                      robust_std, sample_circle, sample_sphere)

_MODULES = ("core", "analytic_geom", "coords", "affine", "acq", "proj",
            "recon", "sino", "image", "phantoms")

__all__ = ["as_vector", "rebin", "robust_std", "censpace", "boundspace",
           "sample_circle", "sample_sphere", "polyfit2d", "huber_lstsq",
           "parabola_vertex", "fit_vee", *_MODULES]


def __getattr__(name):
    """Load a vir module or folder the first time it is used."""
    if name in _MODULES:
        return importlib.import_module(f"vir.{name}")
    raise AttributeError(f"module 'vir' has no attribute {name!r}")


def __dir__():
    """List the core functions and the modules, loaded or not."""
    return sorted(set(globals()) | set(_MODULES))
