"""
Photon attenuation from the NIST XCOM element data: cross sections of the
elements, and mass attenuation coefficients of compounds, mixtures and
named materials.

Based on XCOMPY by D. Rigie (2012), which reads the element files of the
NIST XCOM program (M. J. Berger and J. H. Hubbell); S. Seltzer (NIST)
confirmed in 2012 that these files match the XCOM web database.

Variables
---------
    z         int          atomic number
    e_arr     (n_e,)       photon energies [keV]
    kind      str          interaction: "total", "coh" (coherent), "incoh"
                           (incoherent), "pe" (photoelectric), "ppnuc"
                           (pair production, nuclear field), "ppelec"
                           (pair production, electron field)
    sigma     (n_e,)       cross section [barn/atom]
    mu_rho    (n_e,)       mass attenuation coefficient [cm^2/g]
    mu        (n_e,)       linear attenuation coefficient [1/cm]
    rho       float        density [g/cm^3]
    material  str          formula ("H2O", "Lu1.8Y0.2SiO5"), mixture by mass
                           ("H2O(0.95)NaCl(0.05)") or a name from
                           data/materials.csv ("water", "bone"); a leading
                           "*" is accepted and ignored

Conventions
-----------
Energies are in keV everywhere in xcompy. Element files are read once and
cached. Mixture weights are mass fractions, normalised to sum to 1.
"""

import csv
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d

DATA = Path(__file__).parent / "data"

N_A = 6.02214076e23              # Avogadro constant [1/mol]
BARN = 1e-24                     # [cm^2]
E_PP_NUC = 1.022e3               # pair production thresholds [keV]
E_PP_ELEC = 2.044e3
KINDS = ("total", "coh", "incoh", "pe", "ppnuc", "ppelec")

SYMBOLS = (
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al",
    "Si", "P", "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe",
    "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm",
    "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W",
    "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn",
    "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
    "Es", "Fm")

_ELEMENT = re.compile(r"([A-Z][a-z]?)(\d*\.?\d*)")
_COMPONENT = re.compile(r"([^()]+)\(([^()]+)\)")


# ----------------------------------------------------------------------------
# Elements
# ----------------------------------------------------------------------------
def atomic_number(symbol):
    """
    Return the atomic number of an element symbol.

    Parameters
    ----------
    symbol : str
        Element symbol, e.g. "Gd".

    Returns
    -------
    z : int

    Raises
    ------
    ValueError
        If symbol is not an element from H to Fm.
    """
    try:
        return SYMBOLS.index(symbol) + 1
    except ValueError:
        raise ValueError(f"symbol: unknown element {symbol!r}") from None


def element_symbol(z):
    """
    Return the symbol of an element.

    Parameters
    ----------
    z : int
        Atomic number, 1 to 100.

    Returns
    -------
    symbol : str
    """
    return SYMBOLS[z - 1]


@lru_cache(maxsize=None)
def _element_data(z):
    """Parse the XCOM file of element z (energies in eV, sigma in barn)."""
    with open(DATA / f"MDATX3.{z:03d}", encoding="ascii") as f:
        tok = f.read().split()

    n_shell, n_e = int(tok[2]), int(tok[3])
    i = 4 + 2*n_shell                      # skip shell counts and names
    shell_e = np.array(tok[i:i + n_shell], dtype=float)
    i += n_shell
    columns = np.array(tok[i:i + 6*n_e], dtype=float).reshape(6, n_e)
    e_grid, coh, incoh, pe, ppnuc, ppelec = columns

    # An absorption edge repeats its energy; nudge the repeat up 1 eV so
    # the grid is strictly increasing for interpolation
    e_grid = e_grid.copy()
    for k in range(n_e - 1):
        if e_grid[k + 1] == e_grid[k]:
            e_grid[k + 1] += 1.0

    return {"mass": float(tok[1]), "shell_e": shell_e, "e_grid": e_grid,
            "coh": coh, "incoh": incoh, "pe": pe, "ppnuc": ppnuc,
            "ppelec": ppelec}


def atomic_mass(z):
    """
    Return the atomic mass of an element.

    Parameters
    ----------
    z : int
        Atomic number.

    Returns
    -------
    mass : float
        [g/mol]
    """
    return _element_data(z)["mass"]


def grid_energies(z):
    """
    Return the energies at which XCOM tabulates an element.

    Parameters
    ----------
    z : int
        Atomic number.

    Returns
    -------
    e_arr : (n_e,) ndarray
        Energies [keV], edges included.
    """
    return _element_data(z)["e_grid"]*1e-3


def element_cross_section(z, e_arr=None, kind="total"):
    """
    Return the cross section of an element.

    Parameters
    ----------
    z : int
        Atomic number.
    e_arr : array_like, optional
        Energies [keV]. Default is the element's XCOM grid.
    kind : str, optional
        "total" (default), "coh", "incoh", "pe", "ppnuc" or "ppelec".

    Returns
    -------
    sigma : ndarray
        Cross section [barn/atom]; 0 outside the tabulated range.

    Notes
    -----
    Interpolation follows XCOM: log-log between absorption edges for "pe"
    and "total" (cubic above the last edge), log-log for "coh" and "incoh",
    and for pair production a linear fit of log(sigma*(1 - E_th/E)^3) in E.
    """
    if kind not in KINDS:
        raise ValueError(f"kind: expected one of {KINDS}, got {kind!r}")
    el = _element_data(z)
    grid = el["e_grid"]
    e = grid.copy() if e_arr is None else np.asarray(e_arr, float)*1e3
    e = np.atleast_1d(e)
    sigma = np.zeros(e.shape)

    if kind in ("coh", "incoh"):
        y = el[kind]
        pos = y > 0
        f = interp1d(np.log(grid[pos]), np.log(y[pos]), kind="linear")
        lo, hi = grid[pos].min(), grid[pos].max()
        inside = (e >= lo) & (e <= hi)
        sigma[inside] = np.exp(f(np.log(e[inside])))

    elif kind in ("ppnuc", "ppelec"):
        # XCOM: ln[sigma/(1 - E_th/E)^3] is smooth in ln E above threshold
        e_th = (E_PP_NUC if kind == "ppnuc" else E_PP_ELEC)*1e3   # [eV]
        use = (grid > e_th) & (el[kind] > 0)
        y = np.log(el[kind][use]/(1.0 - e_th/grid[use])**3)
        f = interp1d(np.log(grid[use]), y, kind="linear",
                     fill_value="extrapolate")
        inside = (e > e_th) & (e <= grid.max())
        sigma[inside] = (np.exp(f(np.log(e[inside])))
                         * (1.0 - e_th/e[inside])**3)

    else:
        coeff = el["pe"] if kind == "pe" else (
            el["pe"] + el["coh"] + el["incoh"] + el["ppnuc"] + el["ppelec"])
        n_shell = el["shell_e"].size
        limits = np.concatenate([[grid.min()], el["shell_e"][::-1],
                                 [grid.max()]])
        for k in range(len(limits) - 1):
            e_lo, e_hi = limits[k], limits[k + 1]
            seg = (grid >= e_lo) & (grid < e_hi)
            if k == n_shell:
                f = interp1d(np.log(grid[seg]), np.log(coeff[seg]),
                             kind="cubic", bounds_error=False)
            else:
                f = interp1d(np.log(grid[seg]), np.log(coeff[seg]),
                             kind="linear", fill_value="extrapolate")
            hit = (e >= e_lo) & (e < e_hi)
            sigma[hit] = np.exp(f(np.log(e[hit])))

    return sigma


# ----------------------------------------------------------------------------
# Compounds, mixtures and named materials
# ----------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _materials():
    """Read data/materials.csv into {name: (rho, formula)}."""
    with open(DATA / "materials.csv", newline="", encoding="utf-8") as f:
        return {r["name"]: (float(r["density_g_cm3"]), r["formula"])
                for r in csv.DictReader(f)}


def material_names():
    """
    Return the names of the materials in data/materials.csv.

    Returns
    -------
    names : list of str
    """
    return list(_materials())


def material_density(name):
    """
    Return the density of a named material.

    Parameters
    ----------
    name : str
        Name from data/materials.csv (a leading "*" is ignored).

    Returns
    -------
    rho : float
        [g/cm^3]

    Raises
    ------
    KeyError
        If the material is not in the table.
    """
    return _lookup(name)[0]


def material_formula(name):
    """
    Return the formula or mixture string of a named material.

    Parameters
    ----------
    name : str
        Name from data/materials.csv (a leading "*" is ignored).

    Returns
    -------
    formula : str

    Raises
    ------
    KeyError
        If the material is not in the table.
    """
    return _lookup(name)[1]


def _lookup(name):
    """(rho, formula) of a named material, with a helpful KeyError."""
    name = name.lstrip("*")
    table = _materials()
    if name not in table:
        raise KeyError(f"material {name!r} is not in materials.csv; "
                       f"known: {', '.join(table)}")
    return table[name]


def parse_formula(formula):
    """
    Return the elements of a chemical formula and their mass fractions.

    Parameters
    ----------
    formula : str
        Formula such as "H2O", "NH4MgPO4H12O6" or "Lu1.8Y0.2SiO5"; a
        repeated element is added up.

    Returns
    -------
    z_arr : (n_el,) int ndarray
        Atomic numbers.
    w_arr : (n_el,) ndarray
        Mass fractions, summing to 1.

    Raises
    ------
    ValueError
        If the formula has anything other than element symbols and counts.
    """
    matches = list(_ELEMENT.finditer(formula))
    if not matches or "".join(m.group(0) for m in matches) != formula:
        raise ValueError(f"formula: cannot parse {formula!r}")
    count = {}
    for m in matches:
        z = atomic_number(m.group(1))
        count[z] = count.get(z, 0.0) + (float(m.group(2)) if m.group(2)
                                        else 1.0)
    z_arr = np.array(list(count))
    mass = np.array([count[z]*atomic_mass(z) for z in z_arr])
    return z_arr, mass/mass.sum()


def _components(material):
    """[(formula, mass fraction)] of a formula, mixture or named material."""
    name = material.lstrip("*")
    if name in _materials():
        material = _materials()[name][1]
    parts = _COMPONENT.findall(material)
    if not parts:
        return [(material, 1.0)]
    if "".join(f"{c}({w})" for c, w in parts) != material:
        raise ValueError(f"material: cannot parse mixture {material!r}")
    weights = np.array([float(w) for _, w in parts])
    return [(c, w) for (c, _), w in zip(parts, weights/weights.sum())]


def mass_atten(material, e_arr, kind="total"):
    """
    Return the mass attenuation coefficient of a material.

    Parameters
    ----------
    material : str
        Formula ("H2O"), mixture by mass ("H2O(0.95)NaCl(0.05)") or a name
        from data/materials.csv ("water").
    e_arr : float or array_like
        Energies [keV].
    kind : str, optional
        "total" (default), "coh", "incoh", "pe", "ppnuc" or "ppelec".

    Returns
    -------
    mu_rho : ndarray
        [cm^2/g], same shape as e_arr (at least 1-D).
    """
    e_arr = np.atleast_1d(np.asarray(e_arr, dtype=float))
    mu_rho = np.zeros(e_arr.shape)
    for formula, w_mix in _components(material):
        z_arr, w_arr = parse_formula(formula)
        for z, w in zip(z_arr, w_arr):
            sigma = element_cross_section(int(z), e_arr.ravel(), kind)
            mu_rho += (w_mix*w*sigma*BARN*N_A/atomic_mass(int(z))).reshape(
                e_arr.shape)
    return mu_rho


def linear_atten(material, e_arr, rho=None, kind="total"):
    """
    Return the linear attenuation coefficient of a material.

    Parameters
    ----------
    material : str
        As in mass_atten.
    e_arr : float or array_like
        Energies [keV].
    rho : float, optional
        Density [g/cm^3]. Default is the density in data/materials.csv.
    kind : str, optional
        As in mass_atten. Default is "total".

    Returns
    -------
    mu : ndarray
        [1/cm]
    """
    rho = material_density(material) if rho is None else rho
    return mass_atten(material, e_arr, kind)*rho


def water_mass_energy_absorption(e_arr):
    """
    Return the mass energy-absorption coefficient of water.

    Parameters
    ----------
    e_arr : float or array_like
        Energies [keV], within 1 keV to 20 MeV.

    Returns
    -------
    mu_en_rho : ndarray
        [cm^2/g], log-log interpolated in the NIST table
        (data/water_mu_en.csv).
    """
    table = _water_mu_en()
    e_log = np.log(np.atleast_1d(np.asarray(e_arr, dtype=float)))
    return np.exp(np.interp(e_log, np.log(table[:, 0]), np.log(table[:, 2])))


@lru_cache(maxsize=1)
def _water_mu_en():
    """The NIST water table: energy [keV], mu/rho, mu_en/rho [cm^2/g]."""
    return np.loadtxt(DATA / "water_mu_en.csv", delimiter=",", skiprows=1,
                      encoding="utf-8")
