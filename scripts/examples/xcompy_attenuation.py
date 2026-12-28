"""
Example: X-ray attenuation and beam hardening with xcompy.

Run from a shell:

    python xcompy_attenuation.py [OUT_DIR] [--show]

It writes attenuation.png to OUT_DIR (default: ./figures) and checks the
numbers behind it (against NIST XCOM values), exiting with status 1 if a
check fails.

    left     water's mass attenuation and its parts: photoelectric (pe),
             Compton (incoh) and Rayleigh (coh) scattering
    middle   linear attenuation of a few materials; iodine's K edge
    right    beam hardening: polychromatic line integrals through water
             bend away from the straight line of a single energy (the
             beam's mean energy rises with depth), and the quadratic and
             table corrections straighten them

Energies are keV everywhere. Materials are element symbols, formulas
("H2O") or names from xcompy.material_names(); mass attenuation is
cm^2/g and linear attenuation 1/cm (density from materials.csv unless
rho is given).
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

import xcompy as xc
from _example import Example

EX = Example(sys.argv[1:])


def panel_water(ax):
    e_arr = np.geomspace(5.0, 200.0, 300)
    total = xc.mass_atten("H2O", e_arr)
    ax.loglog(e_arr, total, "k-", lw=2, label="total")
    parts = {}
    for kind, label in (("pe", "photoelectric (pe)"),
                        ("incoh", "Compton (incoh)"),
                        ("coh", "Rayleigh (coh)")):
        parts[kind] = xc.mass_atten("H2O", e_arr, kind=kind)
        ax.loglog(e_arr, parts[kind], "--", label=label)
    ax.set_xlabel("energy [keV]")
    ax.set_ylabel("mass attenuation [cm^2/g]")
    ax.set_ylim(1e-3, 1e2)
    ax.legend(fontsize=7)
    ax.set_title("mass_atten('H2O', e, kind=...)", fontsize=9)

    mu60 = xc.mass_atten("H2O", [60.0])[0]
    EX.check(f"water at 60 keV: {mu60:.4f} cm^2/g (NIST XCOM 0.2059)",
             abs(mu60 - 0.2059) < 0.0005)
    # each part is interpolated in energy on its own, so the sum matches
    # the total to interpolation accuracy, not exactly
    EX.check("parts add up to the total to 0.5% (below pair production)",
             np.allclose(parts["pe"] + parts["incoh"] + parts["coh"],
                         total, rtol=5e-3))
    cross = e_arr[np.argmin(np.abs(parts["pe"] - parts["incoh"]))]
    EX.check(f"photoelectric = Compton for water near 30 keV ({cross:.0f})",
             25.0 < cross < 35.0)


def panel_materials(ax):
    e_arr = np.linspace(15.0, 150.0, 1000)
    for name in ("water", "bone", "Al", "I2"):
        ax.semilogy(e_arr, xc.linear_atten(name, e_arr), label=(
            f"{name} ({xc.material_density(name):g} g/cm^3)"))
    ax.axvline(33.17, color="grey", lw=0.6, ls=":")
    ax.text(34.5, 30.0, "I K edge\n33.17 keV", fontsize=7)
    ax.set_xlabel("energy [keV]")
    ax.set_ylabel("linear attenuation [1/cm]")
    ax.legend(fontsize=7)
    ax.set_title("linear_atten(material, e)", fontsize=9)

    jump = (xc.mass_atten("I2", [33.2])[0]/xc.mass_atten("I2", [33.1])[0])
    EX.check(f"iodine jumps by {jump:.1f}x across its K edge", jump > 4.0)
    hu = xc.mu_to_hu(xc.linear_atten("bone", [60.0])[0],
                     xc.linear_atten("water", [60.0])[0])
    EX.check("water is 0 HU and bone is far above it at 60 keV",
             xc.mu_to_hu(0.2, 0.2) == 0.0 and hu > 1000.0)


def panel_beamhard(ax):
    spec = xc.Spectrum.from_name("spec120")
    mu_eff = xc.water_mu_eff(spec.e_arr, spec.counts)
    lengths = np.linspace(0.0, 40.0, 41)                    # [cm]
    mu = xc.linear_atten("water", spec.e_arr)
    measured = xc.poly_line_ints(xc.energy_line_ints(lengths, mu),
                                 spec.counts)
    coefs = xc.beamhard_coefs(spec.e_arr, spec.counts, lengths, mu_eff)
    quad = xc.beamhard_correct(measured, coefs, mu_eff)
    table = xc.beamhard_table_correct(measured, spec.e_arr, spec.counts,
                                      mu_eff)

    ideal = lengths*mu_eff
    ax.plot(lengths, ideal, "k-", lw=2, label="mu_eff x length (ideal)")
    ax.plot(lengths, measured, "r-", label="poly_line_ints (measured)")
    ax.plot(lengths, quad, "--", label="beamhard_correct (quadratic)")
    ax.plot(lengths, table, ":", lw=2, label="beamhard_table_correct")
    ax.set_xlabel("water path length [cm]")
    ax.set_ylabel("line integral")
    ax.legend(fontsize=7)
    ax.set_title(f"spec120: beam hardening in water\n(mu_eff = {mu_eff:.3f}"
                 " /cm)", fontsize=9)

    EX.check("beam hardening: measured falls below ideal (by >5% at 40 cm)",
             measured[-1] < 0.95*ideal[-1])
    EX.check("quadratic correction within 0.25 (2%) over 0 to 40 cm",
             np.abs(quad - ideal).max() < 0.25)
    EX.check("table correction within 1e-3", np.abs(table - ideal).max()
             < 1e-3)


def main():
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3))
    panel_water(axs[0])
    panel_materials(axs[1])
    panel_beamhard(axs[2])
    fig.tight_layout()
    EX.save(fig, "attenuation.png")
    return EX.finish()


if __name__ == "__main__":
    sys.exit(main())
