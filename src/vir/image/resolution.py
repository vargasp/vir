"""
Spatial resolution of impulses: full width at half maximum (FWHM) along
axes, at any angle and in every direction, line profiles, peak location,
ellipse fits to FWHM contours, and the radially averaged MTF.

Variables
---------
Stems and affixes follow the package variable library (img, shape,
d_pix, ang, n, pt0, pt1). Symbols used only here:

    imp               ndarray   an impulse (image of a point source)
    prof              (n,)      a line profile
    frac              float     level as a fraction of the peak (0.5 for
                                FWHM, 0.1 for FWTM)
    n_dir             int       directions sampled around an impulse
    d_smp             float     sample spacing along profiles [pixels]
    params            (5,)      ellipse (xc, yc, a, b, theta): centre,
                                semi-axes, angle of the a axis [rad]
    n_sigma           float     MTF region radius in Gaussian sigmas
    n_freq            int       FFT size for the MTF

Conventions
-----------
Positions and widths are in pixels (index units) unless d_pix is given.
Images are img[ix, iy(, iz)]. Angles are radians.
"""

import warnings

import numpy as np
from scipy.ndimage import center_of_mass, map_coordinates, rotate
from scipy.spatial import ConvexHull

from vir.coords import cart_to_pol, cart_to_sph, sph_to_cart
from vir.core import sample_circle, sample_sphere
from vir.image.masks import circle_mask
from vir.image.polar import values_on_circle


# ----------------------------------------------------------------------------
# FWHM of profiles
# ----------------------------------------------------------------------------
def fwhm_edge(prof, frac=0.5):
    """
    Return the distance from the peak of one side of a profile to where
    it falls to frac.

    Parameters
    ----------
    prof : (n,) array_like
        One side of a profile, normalised to a peak of 1, with the peak at
        one end (either end).
    frac : float, optional
        Level. Default is 0.5.

    Returns
    -------
    width : float
        Distance [samples] from the peak to the first crossing of frac,
        walking away from the peak, by linear interpolation.

    Raises
    ------
    ValueError
        If the profile never falls below frac, or its peak is below it.
    """
    prof = np.asarray(prof, dtype=float)
    if prof[0] > prof[-1]:
        prof = prof[::-1]                     # peak last
    below = np.flatnonzero(prof[::-1] < frac)
    if below.size == 0:
        raise ValueError(f"profile does not fall below {frac:.2f}")
    k = below[0]                              # steps from the peak
    if k == 0:
        raise ValueError(f"peak is below {frac:.2f}: normalise the profile")
    hi = prof[-k]                             # last value >= frac
    lo = prof[-k - 1]
    return (k - 1) + (hi - frac)/(hi - lo)


def fwhm_1d(prof, allow_multiple_max=True, frac=0.5):
    """
    Return the full width at frac of the peak of a profile.

    Parameters
    ----------
    prof : (n,) array_like
        Profile through a single peak.
    allow_multiple_max : bool, optional
        Allow a flat top of adjacent maximum samples. Default is True.
    frac : float, optional
        Level. Default is 0.5 (FWHM).

    Returns
    -------
    width : float
        Full width [samples].

    Raises
    ------
    ValueError
        If the maximum occurs at separate places, or more than once when
        allow_multiple_max is False.
    """
    prof = np.asarray(prof, dtype=float)
    prof = prof/prof.max()
    i_max = np.flatnonzero(prof == 1.0)
    if i_max.size > 1:
        if not allow_multiple_max:
            raise ValueError("profile has more than one maximum")
        if np.any(np.diff(i_max) != 1):
            raise ValueError("profile is multimodal")
    il, ir = i_max[0], i_max[-1]
    return (fwhm_edge(prof[:il + 1], frac) + fwhm_edge(prof[ir:], frac)
            + (ir - il))


def fwhm_orth(img, allow_multiple_max=True):
    """
    Return the FWHM along each axis through the maximum of an image.

    Parameters
    ----------
    img : 1-D to 3-D array_like
        Image with one maximum.
    allow_multiple_max : bool, optional
        As in fwhm_1d, for each profile. Default is True.

    Returns
    -------
    float or tuple of float
        FWHM per axis [pixels].

    Raises
    ------
    ValueError
        If the image has more than one maximum or more than 3 dimensions.
    """
    img = np.asarray(img, dtype=float)
    if np.count_nonzero(img == img.max()) > 1:
        raise ValueError("image has more than one maximum")
    if img.ndim == 1:
        return fwhm_1d(img, allow_multiple_max)
    if img.ndim > 3:
        raise ValueError("image must have 1 to 3 dimensions")
    ic = np.unravel_index(np.argmax(img), img.shape)
    out = ()
    for ax in range(img.ndim):
        idx = list(ic)
        idx[ax] = slice(None)
        out += (fwhm_1d(img[tuple(idx)], allow_multiple_max),)
    return out


# ----------------------------------------------------------------------------
# Profiles and peaks
# ----------------------------------------------------------------------------
def line_profiles(img, pt0, pt1, d_smp=1.0):
    """
    Return profiles of an image along lines from pt0 towards pt1.

    Parameters
    ----------
    img : 2-D or 3-D array_like
        Image.
    pt0, pt1 : (..., ndim) array_like
        Start and end points [index].
    d_smp : float, optional
        Sample spacing [pixels]. Default is 1.

    Returns
    -------
    prof : (..., n) ndarray
        Linearly interpolated values. Every profile has the samples of the
        longest line, so shorter ones run past their end point.
    """
    pt0 = np.moveaxis(np.asarray(pt0, dtype=float), -1, 0)
    pt1 = np.moveaxis(np.asarray(pt1, dtype=float), -1, 0)
    r_vec = pt1 - pt0
    length = np.linalg.norm(r_vec, axis=0)
    r_hat = r_vec/length
    n_len = int(length.max())
    t = np.linspace(0, n_len, int(n_len/d_smp) + 1)
    coords = np.multiply.outer(r_hat, t) + pt0[..., np.newaxis]
    return map_coordinates(img, coords, order=1)


def peak_center(imp, method="local"):
    """
    Return the position of the peak of an impulse.

    Parameters
    ----------
    imp : 2-D or 3-D array_like
        Impulse.
    method : {"local", "max", "com"}, optional
        "local" (default): the maximum pixel moved by the centre of mass of
        its 3x3(x3) neighbourhood; "max": the maximum pixel; "com": the
        centre of mass of the values above half the maximum. "local" and
        "com" are accurate to about 0.1 pixel for impulses a pixel or two
        wide and pull towards the maximum pixel for wider ones.

    Returns
    -------
    tuple of float
        Peak position [index].
    """
    imp = np.asarray(imp, dtype=float)
    ic = np.array(np.unravel_index(np.argmax(imp), imp.shape))
    if method == "max":
        return tuple(float(i) for i in ic)
    if method == "com":
        top = np.where(imp >= 0.5*imp.max(), imp, 0.0)
        return tuple(center_of_mass(top))
    if method != "local":
        raise ValueError(f"method {method!r}: expected 'local', 'max' or "
                         "'com'")
    crop = imp[tuple(slice(i - 1, i + 2) for i in ic)]
    d_com = np.array(center_of_mass(crop)) - 1
    if np.max(np.abs(d_com)) >= 0.5:
        warnings.warn("the centre of mass is more than half a pixel from the "
                      "maximum pixel", stacklevel=2)
    return tuple(ic + d_com)


def radial_profiles(imp, n_dir=1024):
    """
    Return profiles from the peak of an impulse outwards in n_dir
    directions.

    Parameters
    ----------
    imp : 2-D or 3-D array_like
        Impulse.
    n_dir : int, optional
        Number of directions: around a circle (2-D) or a Fibonacci sphere
        (3-D). Default is 1024.

    Returns
    -------
    prof : (n_dir, n) ndarray
        Profiles, unit sample spacing, starting at the peak.
    angs : (n_dir,) ndarray or ((n_dir,), (n_dir,)) tuple
        Direction of each profile: azimuth (2-D), or azimuth and elevation
        (3-D) [rad], as in vir.coords.
    """
    imp = np.asarray(imp, dtype=float)
    pt_c = np.array(peak_center(imp))
    r = np.max(imp.shape)
    if imp.ndim == 2:
        pts = np.array(sample_circle(r, n_dir))
        angs = cart_to_pol(*pts)[1]
    else:
        pts = np.array(sample_sphere(r, n_dir))
        angs = cart_to_sph(*pts)[1:]
    pt1 = pts.T + pt_c
    pt0 = np.tile(pt_c, (n_dir, 1))
    return line_profiles(imp, pt0, pt1), angs


def clean_profile(prof, frac=0.5):
    """
    Return a profile normalised to a peak of 1 and cut where it first
    rises again (values after that set to 0), clipped at 0.

    Parameters
    ----------
    prof : (n,) array_like
        Profile starting at the peak.
    frac : float, optional
        Level that the cut should lie below; a warning is given if it does
        not. Default is 0.5.

    Returns
    -------
    (n,) ndarray
        A new array; prof is not modified.
    """
    prof = np.array(prof, dtype=float)
    prof /= prof.max()
    rises = np.flatnonzero(np.diff(prof) > 0)
    if rises.size:
        k = rises[0]
        if prof[k] > frac:
            warnings.warn(f"profile rises again at {prof[k]:.4f}, above "
                          f"{frac:.2f}", stacklevel=2)
        prof[k + 1:] = 0.0
    return prof.clip(0.0)


def fwhm_radii(imp, n_dir=128, frac=0.5):
    """
    Return the half width at frac in n_dir directions from the peak.

    Parameters
    ----------
    imp : 2-D or 3-D array_like
        Impulse.
    n_dir : int, optional
        Number of directions. Default is 128.
    frac : float, optional
        Level. Default is 0.5.

    Returns
    -------
    r_arr : (n_dir,) ndarray
        Half widths [pixels].
    angs : as in radial_profiles
    """
    profs, angs = radial_profiles(imp, n_dir)
    r_arr = np.array([fwhm_edge(clean_profile(p, frac), frac)
                      for p in profs])
    return r_arr, angs


def fwhm_surface_area(imp, n_dir=128):
    """
    Return the area of the half-maximum surface of a 3-D impulse (the
    convex hull of the half-width points in n_dir directions).

    Parameters
    ----------
    imp : (nx, ny, nz) array_like
        Impulse.
    n_dir : int, optional
        Number of directions. Default is 128.

    Returns
    -------
    area : float
        [pixels^2]
    """
    r_arr, (az, el) = fwhm_radii(imp, n_dir)
    pts = np.array(sph_to_cart(r_arr, az, el)).T
    return ConvexHull(pts).area


# ----------------------------------------------------------------------------
# FWHM at angles
# ----------------------------------------------------------------------------
def _pad_amounts(n, i):
    """Return (before, after) padding that centres index i in n."""
    pad = int(2*(np.floor(n/2) - i)) if n % 2 else int(2*((n - 1)/2 - i))
    return [max(pad, 0), -min(pad, 0)]


def pad_to_peak(img):
    """
    Return an image zero-padded so its maximum is at the centre.

    Parameters
    ----------
    img : array_like
        Image.

    Returns
    -------
    ndarray
        Padded image.
    """
    img = np.asarray(img)
    ic = np.unravel_index(np.argmax(img), img.shape)
    return np.pad(img, [_pad_amounts(n, i) for n, i in zip(img.shape, ic)])


def fwhm_rotated(img, angs):
    """
    Return the axis FWHMs of an impulse rotated about its peak.

    Parameters
    ----------
    img : 2-D or 3-D array_like
        Impulse.
    angs : float or (n_ang,) array_like (2-D); (3,) or (n_ang, 3)
        array_like (3-D)
        Rotation angles [rad]. In 3-D each row turns about x (the (y, z)
        plane), then y, then z.

    Returns
    -------
    fwhm : (n_ang, ndim) ndarray
        FWHM per axis of each rotated image [pixels]; (ndim,) for a single
        3-D rotation.
    """
    img_pad = pad_to_peak(img)
    angs = np.degrees(angs)
    if img_pad.ndim == 2:
        angs = np.array(angs, ndmin=1)
        return np.array([fwhm_orth(rotate(img_pad, a, reshape=False,
                                          order=1)) for a in angs])
    angs = np.array(angs, ndmin=2)
    out = np.zeros((angs.shape[0], 3))
    for i, (a_x, a_y, a_z) in enumerate(angs):
        rot = rotate(img_pad, a_x, axes=(1, 2), reshape=False, order=1)
        rot = rotate(rot, a_y, axes=(0, 2), reshape=False, order=1)
        rot = rotate(rot, a_z, axes=(0, 1), reshape=False, order=1)
        out[i] = fwhm_orth(rot)
    return out.squeeze()


def fwhm_contour_2d(img, n_ang):
    """
    Return points on the half-maximum contour of a 2-D impulse, from its
    profiles along both axes at n_ang rotations between 0 and pi/2.

    Parameters
    ----------
    img : (nx, ny) array_like
        Impulse.
    n_ang : int
        Rotations (4 points each).

    Returns
    -------
    x, y : (4*n_ang,) ndarray
        Contour points [index of the peak-centred, padded image].
    """
    img_pad = pad_to_peak(img)
    cx, cy = np.unravel_index(np.argmax(img_pad), img_pad.shape)
    angs = np.linspace(0, np.pi/2, n_ang)
    x = np.zeros(4*n_ang)
    y = np.zeros(4*n_ang)
    for i, ang in enumerate(angs):
        rot = rotate(img_pad, np.degrees(ang), reshape=False, order=1)
        rot = rot/rot.max()
        sides = ((rot[cx:, cy][::-1], ang),
                 (rot[:cx + 1, cy], ang + np.pi),
                 (rot[cx, cy:][::-1], ang + np.pi/2),
                 (rot[cx, :cy + 1], ang - np.pi/2))
        for k, (prof, a) in enumerate(sides):
            r = fwhm_edge(prof)
            x[4*i + k] = r*np.cos(a)
            y[4*i + k] = r*np.sin(a)
    return cx - x, y + cy


# ----------------------------------------------------------------------------
# Ellipse fit (replaces scikit-image EllipseModel)
# ----------------------------------------------------------------------------
def fit_ellipse(x, y):
    """
    Return the least-squares ellipse through points (Halir and Flusser,
    "Numerically stable direct least squares fitting of ellipses", 1998).

    Parameters
    ----------
    x, y : (n,) array_like
        Points, n >= 5.

    Returns
    -------
    params : (5,) ndarray
        xc, yc, a, b, theta with a >= b and theta in [0, pi) the angle of
        the a axis from +x [rad].

    Raises
    ------
    ValueError
        If the points do not determine an ellipse.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    # Centre and scale for numerical stability
    mx, my = x.mean(), y.mean()
    s = np.sqrt(np.mean((x - mx)**2 + (y - my)**2))
    xs, ys = (x - mx)/s, (y - my)/s

    D1 = np.column_stack((xs*xs, xs*ys, ys*ys))
    D2 = np.column_stack((xs, ys, np.ones_like(xs)))
    S1, S2, S3 = D1.T @ D1, D1.T @ D2, D2.T @ D2
    T = -np.linalg.solve(S3, S2.T)
    M = S1 + S2 @ T
    M = np.array([M[2]/2, -M[1], M[0]/2])     # C1^-1 M
    eig_val, eig_vec = np.linalg.eig(M)
    eig_vec = np.real(eig_vec)
    cond = 4*eig_vec[0]*eig_vec[2] - eig_vec[1]**2
    ok = np.flatnonzero(cond > 0)
    if ok.size == 0:
        raise ValueError("the points do not determine an ellipse")
    a1 = eig_vec[:, ok[0]]
    A, B, C, Dc, E, F = np.concatenate((a1, T @ a1))

    # Undo the scaling: A x'^2 + ... with x' = (x - mx)/s
    A, B, C = A/s**2, B/s**2, C/s**2
    Dc, E = Dc/s, E/s
    Dn = Dc - 2*A*mx - B*my
    En = E - B*mx - 2*C*my
    Fn = F - Dc*mx - E*my + A*mx**2 + B*mx*my + C*my**2

    # General conic -> centre, axes, angle
    den = B*B - 4*A*C
    xc = (2*C*Dn - B*En)/den
    yc = (2*A*En - B*Dn)/den
    f0 = A*xc**2 + B*xc*yc + C*yc**2 + Dn*xc + En*yc + Fn
    lam, vec = np.linalg.eigh(np.array([[A, B/2], [B/2, C]]))
    ax2 = -f0/lam
    if np.any(ax2 <= 0):
        raise ValueError("the points do not determine an ellipse")
    axes = np.sqrt(ax2)
    i_a = int(np.argmax(axes))
    theta = np.arctan2(vec[1, i_a], vec[0, i_a]) % np.pi
    return np.array([xc, yc, axes[i_a], axes[1 - i_a], theta])


def ellipse_points(params, n=500):
    """
    Return n points on an ellipse.

    Parameters
    ----------
    params : (5,) array_like
        xc, yc, a, b, theta (see fit_ellipse).
    n : int, optional
        Number of points. Default is 500.

    Returns
    -------
    x, y : (n,) ndarray
    """
    xc, yc, a, b, theta = params
    t = np.linspace(0, 2*np.pi, n)
    c, s = np.cos(theta), np.sin(theta)
    return (xc + a*c*np.cos(t) - b*s*np.sin(t),
            yc + a*s*np.cos(t) + b*c*np.sin(t))


# ----------------------------------------------------------------------------
# MTF
# ----------------------------------------------------------------------------
def mtf_radial(img, d_pix=1.0, n_sigma=3.0, n_freq=512, offset=True):
    """
    Return the radially averaged MTF of a 2-D impulse.

    Parameters
    ----------
    img : (nx, ny) array_like
        Impulse.
    d_pix : float, optional
        Pixel size [length]. Default is 1.
    n_sigma : float, optional
        Radius of the impulse region, in Gaussian sigmas estimated from
        the axis FWHMs. Default is 3.
    n_freq : int, optional
        FFT size (even). Default is 512.
    offset : bool or float, optional
        True (default) subtracts the mean of the pixels outside the
        impulse region; a number subtracts that value; False nothing.

    Returns
    -------
    mtf : (n_freq//2,) ndarray
        MTF, 1 at zero frequency.
    freq : (n_freq//2,) ndarray
        Frequencies [cycles/length].
    """
    img = np.asarray(img, dtype=float)
    sigma = max(fwhm_orth(img))/(2*np.sqrt(2*np.log(2)))
    ic = np.unravel_index(np.argmax(img), img.shape)
    roi = circle_mask(img.shape, n_sigma*sigma, ic)
    if offset is True:
        img = img - img[~roi].mean()
    elif offset is not False:
        img = img - offset

    half = n_freq//2
    spec = np.fft.fftshift(np.abs(np.fft.fft2(img, (n_freq, n_freq))))
    spec = spec/spec[half, half]
    mtf = np.empty(half)
    mtf[0] = 1.0
    for i in range(1, half):
        mtf[i] = values_on_circle(spec, i, (half, half)).mean()
    return mtf, np.fft.fftfreq(n_freq, d=d_pix)[:half]
