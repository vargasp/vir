"""
Core helpers used throughout vir: array utilities (including a robust
standard deviation), evenly spaced sampling (sample centres and
boundaries on an axis, points on a circle or a sphere) and fits: a 2-D
polynomial surface, outlier-resistant linear least squares, and the
extremum of a sweep (parabola or V).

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
def robust_std(a):
    """
    Return the robust standard deviation 1.4826*median(|a - median(a)|),
    which equals the standard deviation for Gaussian data and ignores
    outliers.

    Parameters
    ----------
    a : array_like
        Values (any shape).

    Returns
    -------
    float
    """
    a = np.asarray(a)
    return float(1.4826*np.median(np.abs(a - np.median(a))))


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


def huber_lstsq(X, y, w=None, n_iter=8, c=2.5):
    """
    Fit a linear model by weighted least squares that down-weights
    outliers (Huber weights, iteratively reweighted).

    Each pass scales the weights of residuals beyond c robust standard
    deviations by c*sigma/|r|.

    Parameters
    ----------
    X : (n, k) array_like
        Design matrix.
    y : (n,) array_like
        Data.
    w : (n,) array_like, optional
        Prior weights (e.g. 1/variance or a quality score). Default is 1.
    n_iter : int, optional
        Reweighting passes. Default is 8.
    c : float, optional
        Huber threshold [robust standard deviations]. Default is 2.5.

    Returns
    -------
    coef : (k,) ndarray
        Fitted coefficients.
    r : (n,) ndarray
        Residuals y - X @ coef.
    sigma : float
        Robust standard deviation of the residuals.
    cov : (k, k) ndarray
        Covariance of coef.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.ones(y.size) if w is None else np.asarray(w, dtype=float)
    ww = w.copy()
    for _ in range(n_iter):
        sw = np.sqrt(ww)
        coef = np.linalg.lstsq(X*sw[:, np.newaxis], y*sw, rcond=None)[0]
        r = y - X @ coef
        sigma = robust_std(r) + 1e-12
        u = np.abs(r)/(c*sigma)
        ww = w*np.where(u <= 1, 1.0, 1.0/np.maximum(u, 1e-300))
    A = X*np.sqrt(ww)[:, np.newaxis]
    dof = max(y.size - X.shape[1], 1)
    cov = (np.linalg.pinv(A.T @ A)*(np.sum(ww*r**2)/dof)
           / max(ww.mean(), 1e-12))
    return coef, r, sigma, cov


def parabola_vertex(x, y):
    """
    Return the vertex of a parabola fitted to all points by least squares.

    Fitting the whole curve is steadier than a 3-point fit when single
    points jitter.

    Parameters
    ----------
    x, y : (n,) array_like
        Samples, n >= 3.

    Returns
    -------
    x0 : float
        Vertex position; the x of the smallest y when the parabola opens
        downwards (k <= 0).
    x0_err : float
        Standard error of x0 (NaN when k <= 0).
    k : float
        Curvature: y ~ e + b*(x - mean) + k*(x - mean)^2.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xm = x.mean()
    X = np.column_stack([np.ones_like(x), x - xm, (x - xm)**2])
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    _, b, k = coef
    if k <= 0:
        return float(x[np.argmin(y)]), float('nan'), float(k)
    x0 = xm - b/(2*k)
    res = y - X @ coef
    dof = max(x.size - 3, 1)
    cov = np.linalg.pinv(X.T @ X)*(res @ res)/dof
    g = np.array([0.0, -1/(2*k), b/(2*k*k)])             # d x0 / d coef
    return float(x0), float(np.sqrt(max(g @ cov @ g, 0.0))), float(k)


def fit_vee(x, y, minimum=True):
    """
    Return the extremum of a sweep by fitting a smooth V (hyperbola),
    a + b*sqrt((x - e)^2 + w^2).

    The V is a parabola near the optimum and grows linearly away from it,
    as most cost curves of an offset do.

    Parameters
    ----------
    x, y : (n,) array_like
        Sweep, x increasing.
    minimum : bool, optional
        Find a minimum (True) or a maximum. Default is True.

    Returns
    -------
    e : float or None
        Extremum position; None if it is at (or the fit sticks to) an end
        of the sweep, or the fit fails.
    e_err : float or None
        Standard error of e (at least 0.01).
    """
    from scipy.optimize import curve_fit
    x = np.asarray(x, dtype=float)
    yy = np.asarray(y, dtype=float)*(1 if minimum else -1)
    k = int(np.argmin(yy))
    if k == 0 or k == x.size - 1:
        return None, None

    def vee(t, a, b, e, w):
        return a + b*np.sqrt((t - e)**2 + w**2)

    span = float(np.ptp(x))
    try:
        p0 = [yy.min(), (yy.max() - yy.min())/(span/2 + 1e-9), x[k], 0.3]
        p, cov = curve_fit(vee, x, yy, p0=p0,
                           bounds=([-np.inf, 0, x[0], 1e-3],
                                   [np.inf, np.inf, x[-1], span]),
                           maxfev=5000)
        err = (float(np.sqrt(max(cov[2, 2], 0)))
               if np.all(np.isfinite(cov)) else 0.5)
    except (RuntimeError, ValueError):
        return None, None
    if min(p[2] - x[0], x[-1] - p[2]) < 1e-3:
        return None, None
    return float(p[2]), max(err, 0.01)
