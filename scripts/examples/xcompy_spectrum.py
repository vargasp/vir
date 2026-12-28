"""
Example: load a shipped x-ray spectrum with xcompy, filter it, and plot
how filtering hardens the beam.

Run from a shell:

    python xcompy_spectrum.py [OUT_DIR] [--show]

It writes spectrum.png to OUT_DIR (default: ./figures) and checks the
numbers behind it, exiting with status 1 if a check fails, so
scripts/run_examples.py can use it as a test. xcompy.spectrum_names()
lists the shipped spectra (the Accuray spectra moved out of xcompy).
"""

import copy
import sys

import matplotlib.pyplot as plt
import numpy as np

import xcompy
from _example import Example

EX = Example(sys.argv[1:])
check = EX.check


def main():

    print("shipped spectra:", ", ".join(xcompy.spectrum_names()))
    n_photons = 1.0e8
    spec = xcompy.Spectrum.from_name("Boone120kV", n_photons=n_photons)

    check("bins hold n_photons", np.isclose(spec.counts.sum(), n_photons))
    check("energies increase", np.all(np.diff(spec.e_arr) > 0))
    check("no photons above the 120 kV tube voltage",
          np.all(spec.counts[spec.e_arr > 120.0] == 0.0))

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.step(spec.e_arr, spec.w_arr, where="mid", label=(
        f"unfiltered, mean {spec.e_eff():.1f} keV"))

    e_eff = [spec.e_eff()]
    for mm in (2.0, 6.0):
        filt = copy.deepcopy(spec)
        filt.filter("Al", mm/10.0)           # thickness in cm
        e_eff.append(filt.e_eff())
        ax.step(filt.e_arr, filt.w_arr, where="mid", label=(
            f"{mm:g} mm Al, mean {filt.e_eff():.1f} keV"))
        check(f"{mm:g} mm Al keeps n_photons (normalize=True)",
              np.isclose(filt.counts.sum(), n_photons))

    check("filtering raises the mean energy (beam hardening)",
          np.all(np.diff(e_eff) > 0))
    mu = spec.mass_atten_eff("H2O")
    check("water at the mean energy: 0.15 to 0.3 cm^2/g",
          0.15 < mu < 0.3)

    ax.set_xlabel("Energy [keV]")
    ax.set_ylabel("Fraction of photons per bin")
    ax.set_title("Boone 120 kV spectrum, hardened by aluminium")
    ax.legend(fontsize=8)
    fig.tight_layout()
    EX.save(fig, "spectrum.png")
    return EX.finish()


if __name__ == "__main__":
    sys.exit(main())
