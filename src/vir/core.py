"""
Core helpers used throughout vir: array utilities, evenly spaced
sampling (sample centres and boundaries on an axis, points on a circle or
a sphere) and a 2-D polynomial surface fit.

Variables
---------
Stems and affixes follow the package variable library. Symbols used only
here:

    v       scalar or (n,)    value(s) to expand to a vector
    a       ndarray           any array
    c       float             centre of the samples [length]
    az      ndarray           azimuth of each point [rad]
    rho     ndarray           radius of the circle at height z [length]

Conventions
-----------
censpace and boundspace match vir.proj.pf.censpace and boundspace (the
numba versions used inside the projectors): n centres spaced d apart are
centred on c, and the n + 1 boundaries lie half a spacing either side.
"""

import numpy as np


# ----------------------------------------------------------------------------
# Array utilities
# ----------------------------------------------------------------------------
def as_vector(v, n, dtype=float):
    """
    Return a scalar or sequence as a 1-D array of length n.

    Parameters
    ----------
    v : scalar or array_like
        One value (repeated n times) or n values.
    n : int
        Length of the result.
    dtype : data-type, optional
        Data type of the result. Default is float.

    Returns
    -------
    vec : (n,) ndarray

    Raises
    ------
    ValueError
        If v holds more than one value but not n of them.
    """
    vec = np.array(v, dtype=dtype).ravel()
    if vec.size == 1:
        return np.repeat(vec, int(n))
    if vec.size != n:
        raise ValueError(f"v: expected 1 or {n} values, got {vec.size}")
    return vec


def rebin(a, shape):
    """
    Downsample an array by averaging blocks of samples.

    Parameters
    ----------
    a : array_like
        Array to downsample (any number of dimensions).
    shape : int or tuple of int
        New shape, one size per dimension of a (an int applies to every
        dimension). Each new size must divide the old size exactly.

    Returns
    -------
    b : ndarray of the given shape
        Each element is the mean of its block of a.

    Raises
    ------
    ValueError
        If a new size is not a positive divisor of the old size.
    """
    a = np.asarray(a)
    shape = np.broadcast_to(np.asarray(shape, dtype=int), (a.ndim,))
    old = np.array(a.shape)
    if np.any(shape <= 0) or np.any(old % shape):
        raise ValueError(f"shape: {tuple(shape)} must divide {a.shape}")

    factors = old//shape
    blocks = np.column_stack([shape, factors]).ravel()
    return a.reshape(blocks).mean(axis=tuple(range(1, 2*a.ndim, 2)))


# ----------------------------------------------------------------------------
# Sampling
# ----------------------------------------------------------------------------
def censpace(n, d=1.0, c=0.0, dtype=float):
    """
    Return the centres of n samples spaced d apart, centred on c.

    Parameters
    ----------
    n : int
        Number of samples.
    d : float, optional
        Spacing between samples [length]. Default is 1.0.
    c : float, optional
        Centre of the samples [length]. Default is 0.0.
    dtype : data-type, optional
        Data type of the result. Default is float.

    Returns
    -------
    x_arr : (n,) ndarray
        c + d*(i - (n - 1)/2) for i = 0 ... n - 1.
    """
    return np.linspace(-n + 1, n - 1, n, dtype=dtype)*d/2.0 + c


def boundspace(n, d=1.0, c=0.0, dtype=float):
    """
    Return the n + 1 boundaries of n samples spaced d apart, centred on c.

    Parameters
    ----------
    n : int
        Number of samples (the result has n + 1 values).
    d : float, optional
        Spacing between samples [length]. Default is 1.0.
    c : float, optional
        Centre of the samples [length]. Default is 0.0.
    dtype : data-type, optional
        Data type of the result. Default is float.

    Returns
    -------
    x_bnd_arr : (n + 1,) ndarray
        c + d*(i - n/2) for i = 0 ... n.
    """
    return np.linspace(-n, n, n + 1, dtype=dtype)*d/2.0 + c


def sample_circle(r=1.0, n=128):
    """
    Return n evenly spaced points on a circle centred on the origin.

    Parameters
    ----------
    r : float, optional
        Radius [length]. Default is 1.0.
    n : int, optional
        Number of points. Default is 128.

    Returns
    -------
    x, y : (n,) ndarray
        Coordinates, starting on +x and running counter-clockwise.
    """
    az = np.linspace(0.0, 2.0*np.pi, n, endpoint=False)
    return r*np.cos(az), r*np.sin(az)


def sample_sphere(r=1.0, n=512):
    """
    Return n nearly evenly spaced points on a sphere centred on the origin
    (Fibonacci lattice).

    Parameters
    ----------
    r : float, optional
        Radius [length]. Default is 1.0.
    n : int, optional
        Number of points. Default is 512.

    Returns
    -------
    x, y, z : (n,) ndarray
        Coordinates.

    Notes
    -----
    z is evenly spaced from -r to r, both poles included, and each point
    is turned by the golden angle from the one before.
    """
    # pi*(sqrt(5) - 1) is 2*pi minus the golden angle: the same lattice
    az = np.pi*(np.sqrt(5.0) - 1.0)*np.arange(n)
    z = np.linspace(-r, r, n)
    rho = np.sqrt(np.clip(r**2 - z**2, 0.0, None))
    return rho*np.cos(az), rho*np.sin(az), z


# ----------------------------------------------------------------------------
# Fitting
# ----------------------------------------------------------------------------
def polyfit2d(x, y, z, kx=3, ky=3, order=None):
    """
    Fit a 2-D polynomial surface by least squares.

    Parameters
    ----------
    x, y : (nx,), (ny,) array_like
        Grid coordinates.
    z : (nx, ny) array_like
        Surface values, z[ix, iy].
    kx, ky : int, optional
        Highest power of x and of y. Default is 3.
    order : int, optional
        If given, drop the terms x^i y^j with i + j > order (their
        coefficients are 0). Default keeps all.

    Returns
    -------
    coef : ((kx + 1)*(ky + 1),) ndarray
        Coefficients; coef.reshape(kx + 1, ky + 1)[i, j] multiplies
        x^i y^j, so np.polynomial.polynomial.polygrid2d(x, y,
        coef.reshape(kx + 1, ky + 1)) gives the fitted surface (nx, ny).
    residuals, rank, s :
        The rest of numpy.linalg.lstsq's result.
    """
    xg, yg = np.meshgrid(np.asarray(x, dtype=float),
                         np.asarray(y, dtype=float), indexing='ij')
    cols = []
    for i, j in np.ndindex(kx + 1, ky + 1):
        if order is not None and i + j > order:
            cols.append(np.zeros(xg.size))
        else:
            cols.append((xg**i*yg**j).ravel())
    return np.linalg.lstsq(np.column_stack(cols),
                           np.ravel(np.asarray(z, dtype=float)), rcond=None)
