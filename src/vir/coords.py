"""
Conversions between Cartesian, polar and spherical coordinates.

Variables
---------
Stems follow the package variable library: x, y, z Cartesian coordinates;
r radius; az azimuth from +x towards +y; el elevation from the xy plane
towards +z (not the polar angle from +z). All functions broadcast.
"""

import numpy as np


def cart_to_pol(x, y):
    """
    Convert Cartesian to polar coordinates.

    Parameters
    ----------
    x, y : float or array_like
        Cartesian coordinates [length].

    Returns
    -------
    r : float or ndarray
        Radius [length].
    az : float or ndarray
        Azimuth from +x towards +y, in (-pi, pi] [rad].
    """
    return np.hypot(x, y), np.arctan2(y, x)


def pol_to_cart(r, az):
    """
    Convert polar to Cartesian coordinates.

    Parameters
    ----------
    r : float or array_like
        Radius [length].
    az : float or array_like
        Azimuth from +x towards +y [rad].

    Returns
    -------
    x, y : float or ndarray
        Cartesian coordinates [length].
    """
    return r*np.cos(az), r*np.sin(az)


def cart_to_sph(x, y, z):
    """
    Convert Cartesian to spherical coordinates (azimuth and elevation).

    Parameters
    ----------
    x, y, z : float or array_like
        Cartesian coordinates [length].

    Returns
    -------
    r : float or ndarray
        Radius [length].
    az : float or ndarray
        Azimuth from +x towards +y, in (-pi, pi] [rad].
    el : float or ndarray
        Elevation from the xy plane towards +z, in [-pi/2, pi/2] [rad].
    """
    rho = np.hypot(x, y)
    return np.hypot(rho, z), np.arctan2(y, x), np.arctan2(z, rho)


def sph_to_cart(r, az, el):
    """
    Convert spherical (azimuth and elevation) to Cartesian coordinates.

    Parameters
    ----------
    r : float or array_like
        Radius [length].
    az : float or array_like
        Azimuth from +x towards +y [rad].
    el : float or array_like
        Elevation from the xy plane towards +z [rad].

    Returns
    -------
    x, y, z : float or ndarray
        Cartesian coordinates [length].
    """
    rho = r*np.cos(el)
    return rho*np.cos(az), rho*np.sin(az), r*np.sin(el)
