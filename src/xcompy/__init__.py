"""
xcompy: photon attenuation from the NIST XCOM data, and the x-ray spectra,
beam-hardening correction and polychromatic line integrals built on it.
Depends on numpy and scipy. Energies are in keV throughout.

Modules
-------
attenuation   mass_atten, linear_atten, element_cross_section,
              parse_formula, material_density, material_formula, ...
spectrum      Spectrum, load_spectrum, spectrum_names
beamhard      beamhard_coefs, beamhard_correct, beamhard_table_correct,
              water_mu_eff
line_ints     energy_line_ints, poly_line_ints, mean_line_ints,
              transmission, line_ints_from_transmission,
              detector_efficiency, mu_to_hu

Every public name is also available as xcompy.<name>. Renamed functions
and behaviour changes are listed in MIGRATION.md next to this file.
"""

from xcompy.attenuation import (atomic_mass, atomic_number,
                                element_cross_section, element_symbol,
                                grid_energies, linear_atten, mass_atten,
                                material_density, material_formula,
                                material_names, parse_formula,
                                water_mass_energy_absorption)
from xcompy.beamhard import (beamhard_coefs, beamhard_correct,
                             beamhard_table_correct, water_mu_eff)
from xcompy.line_ints import (detector_efficiency, energy_line_ints,
                              line_ints_from_transmission, mean_line_ints,
                              mu_to_hu, poly_line_ints, transmission)
from xcompy.spectrum import Spectrum, load_spectrum, spectrum_names

__all__ = ["mass_atten", "linear_atten", "element_cross_section",
           "atomic_mass", "atomic_number", "element_symbol", "grid_energies",
           "parse_formula", "material_names", "material_density",
           "material_formula", "water_mass_energy_absorption", "Spectrum",
           "load_spectrum", "spectrum_names", "beamhard_coefs",
           "beamhard_correct", "beamhard_table_correct", "water_mu_eff",
           "energy_line_ints", "mean_line_ints", "poly_line_ints",
           "transmission", "line_ints_from_transmission",
           "detector_efficiency", "mu_to_hu"]
