"""
Load a shipped x-ray spectrum with xcompy and print its bins and totals.

Ported from the old vir/processing/Example_Scripts/spectrums_examples.py.
The Accuray spectra it used moved out of xcompy; xcompy.spectrum_names()
lists the shipped ones. Run from a shell: python spectrum_example.py
"""

import numpy as np

import xcompy


def main():
    print("Shipped spectra:", xcompy.spectrum_names())

    spec = xcompy.Spectrum.from_name("Boone120kV", n_photons=164430556)

    # Energies [keV] and photons per bin
    print(spec.e_arr)
    print(spec.counts)

    # The samples as loaded (scaled to n_photons)
    print(spec.e_samp)
    print(spec.c_samp)

    # Total photons, three ways
    print(spec.n_photons)
    print(spec.counts.sum())
    print(np.trapezoid(spec.c_samp, x=spec.e_samp) if not spec.uniform
          else spec.c_samp.sum())


if __name__ == "__main__":
    main()
