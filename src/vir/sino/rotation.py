"""
Rotation centre and rotation-axis wobble from sinograms.

The centre of gravity (cog) of a parallel-beam view of an object moves on
a sine with the gantry angle: its offset is the rotation centre on the
detector, and its amplitude and phase locate the object. Fitting the
sine per detector row gives the rotation centre and, from how the fit
changes with row, the axis wobble; the per-view misfit gives the
rotation-axis error, which correct_rotation_axis removes. opposed_center
finds the centre without the sine model, from views half a rotation
apart.

Variables
---------
Stems and affixes follow the package variable library (sino, ang_arr, na,
nu, nv, u_arr). Symbols used only here:

    cog               (na,) or (na, nv)  centre of gravity along u
    offset            float     sine offset: rotation centre on the
                                detector [bins, or u_arr units]
    amplitude         float     sine amplitude [same units]
    phase             float     sine phase [rad]
    err               float     sum of the fit's parameter variances
                                (inf for an exact fit)
    n_air             int       bins at each detector edge that see air
    n_skip            int       bins dropped at each edge (e.g. stage
                                acceleration)
    i0                float     unattenuated intensity when n_air = 0

Conventions
-----------
Sinograms are (na, nu) or (na, nv, nu). Positions are bin indices (bin
0 at 0) unless u_arr is given. The model is

    cog(ang) = offset + amplitude*cos(ang + phase),

which in the vir.proj geometry is the projection of a point at
amplitude*(sin phase, cos phase) through a rotation centre at offset.
Fits are returned with amplitude >= 0 and phase in [0, 2*pi).
"""

import warnings

import numpy as np
from scipy.ndimage import shift as nd_shift
from scipy.optimize import OptimizeWarning, curve_fit

TWO_PI = 2.0*np.pi


def center_of_gravity(sino, u_arr=None):
    """
    Return the centre of gravity of each view along the detector u axis.

    Parameters
    ----------
    sino : (na, nu) or (na, nv, nu) array_like
        Sinogram.
    u_arr : (nu,) array_like, optional
        Bin positions. Default is the bin index (0 to nu - 1).

    Returns
    -------
    cog : (na,) or (na, nv) ndarray
        Centre of gravity; NaN where a view sums to 0.
    """
    sino = np.asarray(sino, dtype=float)
    nu = sino.shape[-1]
    if u_arr is None:
        u_arr = np.arange(nu, dtype=float)
    u_arr = np.asarray(u_arr, dtype=float)
    total = sino.sum(axis=-1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.sum(sino*u_arr, axis=-1)/total


def cog_sine(ang, offset, amplitude, phase):
    """Return offset + amplitude*cos(ang + phase), the cog model."""
    return offset + amplitude*np.cos(ang + phase)


def _canonical(params):
    """Make amplitude >= 0 and phase in [0, 2*pi) (same curve)."""
    offset, amplitude, phase = params
    if amplitude < 0:
        amplitude, phase = -amplitude, phase + np.pi
    return offset, amplitude, phase % TWO_PI


def _fit_one(ang_arr, cog):
    """Fit cog_sine to one row; NaN parameters if the row has no data."""
    ok = np.isfinite(cog)
    if ok.sum() < 4:
        return np.full(4, np.nan)
    ang_arr, cog = ang_arr[ok], cog[ok]
    p0 = (cog.mean(), 0.5*(cog.max() - cog.min()),
          -ang_arr[np.argmax(cog)])
    with warnings.catch_warnings():
        # an exact fit has no residual, so its covariance is inf
        warnings.simplefilter("ignore", OptimizeWarning)
        params, cov = curve_fit(cog_sine, ang_arr, cog, p0=p0)
    return np.array(_canonical(params) + (np.trace(cov),))


def fit_cog_sine(sino, ang_arr, u_arr=None, ia=None):
    """
    Fit the centre-of-gravity sine of a sinogram, per detector row.

    Parameters
    ----------
    sino : (na, nu) or (na, nv, nu) array_like
        Parallel-beam sinogram (line integrals).
    ang_arr : (na,) array_like
        Gantry angles [rad].
    u_arr : (nu,) array_like, optional
        Bin positions. Default is the bin index.
    ia : index array, slice or mask, optional
        Views to use, e.g. slice(0, None, 2) for the even views. Default
        is all.

    Returns
    -------
    params : (4,) or (nv, 4) ndarray
        offset, amplitude, phase and err per row (see the module notes);
        NaN for rows with fewer than 4 usable views.

    Notes
    -----
    To move the rotation centre to the detector centre, shift by
    (nu - 1)/2 - offset bins with shift_sino.
    """
    ang_arr = np.asarray(ang_arr, dtype=float)
    cog = center_of_gravity(sino, u_arr)
    if ia is not None:
        ang_arr, cog = ang_arr[ia], cog[ia]
    if cog.ndim == 1:
        return _fit_one(ang_arr, cog)
    return np.array([_fit_one(ang_arr, cog[:, iv])
                     for iv in range(cog.shape[1])])


def _align_phases(wave):
    """
    Make phases consistent across rows (wave is (nv, 3): offset,
    amplitude, phase), so the amplitude can be read as a tilt: rows
    split into two phase groups pi apart get one phase and a signed
    amplitude, and the phase is flipped by pi if the amplitude then falls
    with row.
    """
    wave = wave.copy()
    ok = np.isfinite(wave[:, 2])
    phase = wave[:, 2]
    phase[ok] %= TWO_PI

    counts, edges = np.histogram(phase[ok], bins=np.linspace(0, TWO_PI, 8))
    if np.sum(counts > 0) == 2:
        i0, i1 = np.argsort(counts)[-2:]
        in0 = ok & (phase > edges[i0]) & (phase < edges[i0 + 1])
        in1 = ok & (phase > edges[i1]) & (phase < edges[i1 + 1])
        diff = phase[in1].mean() - phase[in0].mean()
        if np.isclose(diff, np.pi, atol=0.01):
            phase[in0] += np.pi
            wave[in0, 1] *= -1.0
        elif np.isclose(-diff, np.pi, atol=0.01):
            phase[in0] -= np.pi
            wave[in0, 1] *= -1.0

    if ok.sum() >= 2:
        rows = np.flatnonzero(ok)
        if np.polyfit(rows, wave[ok, 1], 1)[0] < 0:
            phase[ok] += np.pi
            wave[ok, 1] *= -1.0
            phase[ok] %= TWO_PI
    return wave


def estimate_wobble(sino, ang_arr, u_arr=None):
    """
    Return the cog sine of every row with phases made consistent across
    rows, from which the rotation-axis tilt and wobble can be read.

    Parameters
    ----------
    sino : (na, nv, nu) array_like
        Parallel-beam sinogram.
    ang_arr : (na,) array_like
        Gantry angles [rad].
    u_arr : (nu,) array_like, optional
        Bin positions. Default is the bin index.

    Returns
    -------
    wave : (nv, 3) ndarray
        offset, amplitude and phase per row. Rows whose fitted phases
        differ by pi share one phase with a signed amplitude, and the sign
        is chosen so the amplitude rises with row. NaN for empty rows.
    """
    wave = fit_cog_sine(sino, ang_arr, u_arr)[:, :3]
    return _align_phases(wave)


def _opposed_pairs(ang_arr, step):
    """Return (i, j) view pairs whose angles differ by pi: within half a
    view step if any pair is, else within 1.01 steps (a scan over pi
    without its end point). Every step-th pair is kept."""
    ang_arr = np.asarray(ang_arr, dtype=float)
    d_ang = np.abs(np.median(np.diff(ang_arr)))
    pairs = []
    for tol in (0.5*d_ang, 1.01*d_ang):
        for i, ang in enumerate(ang_arr):
            diff = np.abs(ang_arr - ang - np.pi)
            j = int(np.argmin(diff))
            if j > i and diff[j] <= tol:
                pairs.append((i, j))
        if pairs:
            break
    if step is None:
        step = max(1, len(pairs)//64)
    return pairs[::step]


def opposed_center(sino, ang_arr, highpass=15.0, max_shift=200, step=None):
    """
    Return the rotation centre from opposed views.

    A view and the view half a rotation later are mirror images about the
    rotation centre c: p(ang + pi, u) = p(ang, 2c - u). Each view is
    high-pass filtered and normalised, the mirrored partners are
    cross-correlated (summed over all pairs) and the peak refined with a
    parabola. Over pi with endpoint-free angles, the first and last view
    (one step short of pi) are the one pair.

    Use with: real (noisy) data; needs no model of the object.

    Parameters
    ----------
    sino : (na, nu) array_like
        Sinogram, one detector row.
    ang_arr : (na,) array_like
        Gantry angles [rad], evenly spaced.
    highpass : float, optional
        Sigma of the Gaussian removed from each view [bins]. Default is
        15.
    max_shift : int, optional
        Largest |2c - (nu - 1)| searched [bins]. Default is 200.
    step : int, optional
        Use every step-th pair. Default keeps about 64 pairs.

    Returns
    -------
    center : float or None
        Rotation centre [bin index]; vir.proj's detector shift is
        su = (nu - 1)/2 - center. None if no views are pi apart.
    ncc : float
        Correlation at the peak.
    n_pairs : int
        Pairs used.
    """
    from scipy.ndimage import gaussian_filter1d
    s = np.asarray(sino, dtype=np.float32)
    nu = s.shape[1]
    pairs = _opposed_pairs(ang_arr, step)
    if not pairs:
        return None, float('nan'), 0

    def prep(row):
        row = row - gaussian_filter1d(row, highpass)
        return (row - row.mean())/(row.std() + 1e-20)

    F = np.zeros(2*nu, np.complex64)
    for ia, ja in pairs:
        x, y = prep(s[ia]), prep(s[ja][::-1])
        F += np.fft.fft(x, 2*nu)*np.conj(np.fft.fft(y, 2*nu))
    cc = np.real(np.fft.ifft(F))/(len(pairs)*nu)
    lags = np.r_[np.arange(nu), np.arange(-nu, 0)]
    keep = np.abs(lags) <= max_shift
    cc, lags = cc[keep], lags[keep]
    order = np.argsort(lags)
    cc, lags = cc[order], lags[order]
    k = int(np.argmax(cc))
    d = 0.0
    if 0 < k < cc.size - 1:
        den = cc[k - 1] - 2*cc[k] + cc[k + 1]
        d = 0.5*(cc[k - 1] - cc[k + 1])/den if den != 0 else 0.0
    # x(u) = y(u - shift) with y(u) = p(nu - 1 - u) = p(2c - u)
    return float((nu - 1 + lags[k] + d)/2), float(cc[k]), len(pairs)


def air_normalize(sino, n_air=10, n_skip=0, i0=None, log=True):
    """
    Return line integrals (or transmission) of raw intensity views, with
    the unattenuated intensity taken from the air at the detector edges.

    Parameters
    ----------
    sino : (na, nu) or (na, nv, nu) array_like
        Raw intensities.
    n_air : int, optional
        Bins at each edge (after n_skip) that see only air; the air
        intensity is the line through the mean of the left ones and the
        mean of the right ones, each placed at the centre of its region.
        Default is 10. With 0, i0 is used.
    n_skip : int, optional
        Bins dropped at each edge. Default is 0.
    i0 : float, optional
        Unattenuated intensity, needed when n_air is 0.
    log : bool, optional
        Return -log(I/I0) (True, default) or I/I0.

    Returns
    -------
    sino_n : (na, nu - 2*n_skip) or (na, nv, nu - 2*n_skip) ndarray
        Normalised sinogram (float64).

    Raises
    ------
    ValueError
        If n_air is 0 and i0 is not given, or the edges overlap.
    """
    sino = np.asarray(sino, dtype=float)
    nu = sino.shape[-1]
    sino = sino[..., n_skip:nu - n_skip]
    nu = sino.shape[-1]
    if n_air > 0:
        if 2*n_air > nu:
            raise ValueError(f"n_air = {n_air}: the air regions overlap "
                             f"({nu} bins after n_skip)")
        # Each mean belongs to the centre of its air region; the line
        # through the two is exact for a linearly varying air intensity
        air_l = sino[..., :n_air].mean(axis=-1, keepdims=True)
        air_r = sino[..., nu - n_air:].mean(axis=-1, keepdims=True)
        iu_l = (n_air - 1)/2.0
        iu_r = nu - 1 - iu_l
        frac = (np.arange(nu) - iu_l)/(iu_r - iu_l)
        air = air_l + frac*(air_r - air_l)
    elif i0 is None:
        raise ValueError("n_air = 0 needs i0")
    else:
        air = float(i0)
    trans = sino/np.clip(air, 1e-5, None)
    return -np.log(trans) if log else trans


def shift_sino(sino, shift, order=1):
    """
    Return a sinogram shifted along the detector u axis.

    Parameters
    ----------
    sino : (na, nu) or (na, nv, nu) array_like
        Sinogram.
    shift : float or (na,) array_like
        Shift [bins], one for all views or one per view; positive moves
        the data to higher u.
    order : int, optional
        Spline order. Default is 1 (linear).

    Returns
    -------
    sino_s : ndarray
        Shifted sinogram (float64); edge values extend into the gap.
    """
    sino = np.asarray(sino, dtype=float)
    shift = np.asarray(shift, dtype=float)
    if shift.ndim == 0:
        vec = np.zeros(sino.ndim)
        vec[-1] = shift
        return nd_shift(sino, vec, order=order, mode='nearest')
    vec = np.zeros(sino.ndim - 1)
    out = np.empty_like(sino)
    for ia in range(sino.shape[0]):
        vec[-1] = shift[ia]
        out[ia] = nd_shift(sino[ia], vec, order=order, mode='nearest')
    return out


def rotation_axis_errors(sino, ang_arr, max_error=10.0):
    """
    Return the per-view rotation-axis error: the fitted cog sine minus
    the measured cog, averaged over the detector rows that fit well.

    Parameters
    ----------
    sino : (na, nv, nu) array_like
        Parallel-beam sinogram (line integrals).
    ang_arr : (na,) array_like
        Gantry angles [rad].
    max_error : float, optional
        Rows whose largest misfit reaches this many bins are left out.
        Default is 10.

    Returns
    -------
    err_arr : (na,) ndarray
        Mean misfit per view [bins]; NaN if no row qualifies.
    good : (nv,) bool ndarray
        Rows used.
    """
    ang_arr = np.asarray(ang_arr, dtype=float)
    cog = center_of_gravity(sino)
    nv = cog.shape[1]
    err_sum = np.zeros(cog.shape[0])
    good = np.zeros(nv, dtype=bool)
    for iv in range(nv):
        params = _fit_one(ang_arr, cog[:, iv])
        if not np.isfinite(params[0]):
            continue
        misfit = cog_sine(ang_arr, *params[:3]) - cog[:, iv]
        if np.all(np.isfinite(misfit)) and np.abs(misfit).max() < max_error:
            err_sum += misfit
            good[iv] = True
    n_good = good.sum()
    if n_good == 0:
        return np.full(cog.shape[0], np.nan), good
    return err_sum/n_good, good


def correct_rotation_axis(sino, ang_arr, max_error=10.0, order=1):
    """
    Return a sinogram with the per-view rotation-axis error removed.

    Each view is shifted along u by its error from rotation_axis_errors,
    which moves its centre of gravity onto the fitted sine.

    Parameters
    ----------
    sino : (na, nv, nu) array_like
        Parallel-beam sinogram (line integrals).
    ang_arr : (na,) array_like
        Gantry angles [rad].
    max_error : float, optional
        As in rotation_axis_errors. Default is 10.
    order : int, optional
        Spline order of the shift. Default is 1.

    Returns
    -------
    sino_c : (na, nv, nu) ndarray
        Corrected sinogram.
    err_arr : (na,) ndarray
        The shifts applied [bins].

    Raises
    ------
    ValueError
        If no row fits within max_error.
    """
    err_arr, good = rotation_axis_errors(sino, ang_arr, max_error)
    if not good.any():
        raise ValueError(f"no detector row fits within {max_error} bins")
    return shift_sino(sino, err_arr, order), err_arr
