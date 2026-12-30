"""
Spatial resolution: widths of impulses and features, peak location,
ellipse fits to FWHM contours, the MTF, edge gradients, and the noise
measures needed to compare resolution in real reconstructions.

Which functions to use
----------------------
Simulated, noiseless impulses (an exact PSF, no noise, zero background):
    fwhm_edge, fwhm_1d, fwhm_orth, peak_center, radial_profiles,
    clean_profile, fwhm_radii, fwhm_surface_area, pad_to_peak,
    fwhm_rotated, fwhm_contour_2d, mtf_radial; and in vir.image.psf,
    fit_gaussian_2d and fit_gaussian_3d. They read widths straight off
    half-maximum crossings or fit without a background, so noise and a
    non-zero baseline bias them.
Real (noisy) data (reconstructions of a small feature):
    find_feature, noise_std, noise_region, noise_acf_halfwidth,
    noise_cell_size, feature_window, fit_feature_gaussian; and the whole
    analysis of one image, analyse_feature, with feature_profile (data
    and model along an axis) and blur_pairs (compare several images).
    These smooth before searching, fit a background, and scale the fit
    errors for noise that neighbouring voxels share. vt.resolution draws
    their results.
Either:
    line_profiles, fit_ellipse, ellipse_points, filter_sobel,
    blur_difference, fit_width_keys.

Every public function's docstring says which of these it is for.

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
    c                 (2,)      feature position (ix, iy) [index units]
    half, half_z      int       feature window half-widths [elements]
    d_vox             (ndim,)   element size per axis [length]
    cell              float     elements per independent noise sample

Conventions
-----------
Positions and widths are in pixels (index units) unless d_pix or d_vox
is given. Images are img[ix, iy(, iz)]. Angles are radians.
"""

import warnings

import numpy as np
from scipy.ndimage import (center_of_mass, gaussian_filter,
                           gaussian_filter1d, map_coordinates, rotate,
                           sobel)
from scipy.optimize import curve_fit
from scipy.spatial import ConvexHull

from vir.coords import cart_to_pol, cart_to_sph, sph_to_cart
from vir.core import sample_circle, sample_sphere
from vir.image.masks import circle_mask
from vir.image.polar import values_on_circle


# ----------------------------------------------------------------------------
# Simulated (noiseless) impulses: FWHM of profiles
# ----------------------------------------------------------------------------
def fwhm_edge(prof, frac=0.5):
    """
    Return the distance from the peak of one side of a profile to where
    it falls to frac.

    Use with: simulated, noiseless impulses.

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

    Use with: simulated, noiseless impulses.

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

    Use with: simulated, noiseless impulses.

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
# Simulated (noiseless) impulses: peaks and radial profiles
# ----------------------------------------------------------------------------
def peak_center(imp, method="local"):
    """
    Return the position of the peak of an impulse.

    Use with: simulated, noiseless impulses.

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

    Use with: simulated, noiseless impulses.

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

    Use with: simulated, noiseless impulses.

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

    Use with: simulated, noiseless impulses.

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

    Use with: simulated, noiseless impulses.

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
# Simulated (noiseless) impulses: FWHM at angles
# ----------------------------------------------------------------------------
def _pad_amounts(n, i):
    """Return (before, after) padding that centres index i in n."""
    pad = int(2*(np.floor(n/2) - i)) if n % 2 else int(2*((n - 1)/2 - i))
    return [max(pad, 0), -min(pad, 0)]


def pad_to_peak(img):
    """
    Return an image zero-padded so its maximum is at the centre.

    Use with: simulated, noiseless impulses.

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

    Use with: simulated, noiseless impulses.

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

    Use with: simulated, noiseless impulses.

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
# Simulated (noiseless) impulses: MTF
# ----------------------------------------------------------------------------
def mtf_radial(img, d_pix=1.0, n_sigma=3.0, n_freq=512, offset=True):
    """
    Return the radially averaged MTF of a 2-D impulse.

    Use with: simulated, noiseless impulses.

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


# ----------------------------------------------------------------------------
# Simulated or real data: profiles, ellipses and edges
# ----------------------------------------------------------------------------
def line_profiles(img, pt0, pt1, d_smp=1.0):
    """
    Return profiles of an image along lines from pt0 towards pt1.

    Use with: simulated or real data.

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


def fit_ellipse(x, y):
    """
    Return the least-squares ellipse through points (Halir and Flusser,
    "Numerically stable direct least squares fitting of ellipses", 1998).

    Use with: simulated or real data.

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

    Use with: simulated or real data.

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


def filter_sobel(img, magnitude=True):
    """
    Return the Sobel gradient magnitude of an image, or its gradients.

    Use with: simulated or real data.

    Parameters
    ----------
    img : ndarray
        Image or volume, any number of dimensions.
    magnitude : bool, optional
        If True (default), return the gradient magnitude; if False, the
        gradient along each axis.

    Returns
    -------
    grad : ndarray or tuple of ndarray
        sqrt(sum of squared gradients), same shape as img; or one Sobel
        gradient per axis, in axis order.
    """
    img = np.asarray(img, dtype=float)
    grads = tuple(sobel(img, axis=k) for k in range(img.ndim))
    if not magnitude:
        return grads
    return np.sqrt(sum(g*g for g in grads))


# ----------------------------------------------------------------------------
# Real (noisy) data: finding a feature and measuring the noise
# ----------------------------------------------------------------------------
def find_feature(img, smooth=1.5, border=10):
    """
    Return the (ix, iy) position of the brightest compact feature.

    Use with: real (noisy) data.

    Parameters
    ----------
    img : (nx, ny) or (nx, ny, nz) array_like
        Image or volume; a volume is averaged over z first.
    smooth : float, optional
        Gaussian smoothing [pixels] applied before the maximum is taken, so
        single noisy pixels do not win. Default is 1.5.
    border : int, optional
        Pixels at each edge that are ignored. Default is 10.

    Returns
    -------
    ix, iy : int
        Index of the smoothed maximum.

    Raises
    ------
    ValueError
        If the border leaves no pixels.
    """
    img = np.asarray(img, dtype=float)
    if img.ndim == 3:
        img = img.mean(axis=2)
    nx, ny = img.shape
    if 2*border >= min(nx, ny):
        raise ValueError(f"border={border} leaves no pixels of {img.shape}")
    sub = gaussian_filter(img, smooth)[border:nx - border, border:ny - border]
    ix, iy = np.unravel_index(np.argmax(sub), sub.shape)
    return int(ix) + border, int(iy) + border


def noise_std(img, exclude=None):
    """
    Return the standard deviation of the elements outside a mask.

    Use with: real (noisy) data.

    Parameters
    ----------
    img : ndarray
        Image or volume.
    exclude : bool array_like, optional
        True for elements to leave out (the feature). It may have fewer
        dimensions than img: an (nx, ny) mask for an (nx, ny, nz) volume
        leaves the same pixels out of every z slice. Default uses all.

    Returns
    -------
    float
        Standard deviation of the remaining elements.

    Raises
    ------
    ValueError
        If the mask leaves nothing.
    """
    img = np.asarray(img, dtype=float)
    if exclude is None:
        return float(img.std())
    exclude = np.asarray(exclude, dtype=bool)
    exclude = exclude.reshape(exclude.shape + (1,)*(img.ndim - exclude.ndim))
    keep = np.broadcast_to(~exclude, img.shape)
    if not keep.any():
        raise ValueError("exclude: leaves no elements")
    return float(img[keep].std())


def noise_region(img, c, size=35, keep_out=15):
    """
    Return the corner block of an image farthest from a feature.

    Use with: real (noisy) data.

    Parameters
    ----------
    img : ndarray
        Image or volume.
    c : array_like
        Feature position [index units] on the first len(c) axes (usually
        (ix, iy)); later axes are kept whole.
    size : int, optional
        Largest block size along each of those axes. Default is 35.
    keep_out : int, optional
        The block stops this many elements short of the feature on each
        of those axes, so it holds noise only. Default is 15.

    Returns
    -------
    ndarray
        A view of the block, for noise_acf_halfwidth.

    Raises
    ------
    ValueError
        If keep_out leaves no room for a block on some axis.
    """
    img = np.asarray(img)
    sl = []
    for k, (n, ck) in enumerate(zip(img.shape, c)):
        ck = int(round(ck))
        if ck > n//2:                           # feature high: low corner
            a, b = 0, min(size, ck - keep_out)
        else:
            a, b = max(n - size, ck + keep_out + 1), n
        if b - a < 2:
            raise ValueError(f"axis {k}: no room for a noise block "
                             f"{keep_out} from c = {ck} (n = {n})")
        if b - a < 20:
            warnings.warn(f"axis {k}: noise block is only {b - a} elements;"
                          " noise_acf_halfwidth will be biased low")
        sl.append(slice(a, b))
    return img[tuple(sl)]


def noise_acf_halfwidth(region, axis=None, detrend="line"):
    """
    Return the half width at half height of the noise autocorrelation.

    Use with: real (noisy) data.

    Parameters
    ----------
    region : ndarray
        Noise only (no feature), e.g. from noise_region.
    axis : int, optional
        Axis to measure. Default measures every axis.
    detrend : {"line", "mean"}, optional
        "line" (default) removes the mean of every line along the axis, so
        slow trends (cupping, drift) do not count as correlation; "mean"
        removes only the block's mean, which is less biased on short
        blocks but counts trends.

    Returns
    -------
    float or (ndim,) ndarray
        Lag [samples] at which the autocorrelation, averaged over the other
        axes, falls to 0.5 (linear interpolation between lags). White noise
        gives 0.5; noise smoothed by a Gaussian of sigma s gives about
        1.67 s. Returns the axis length if it never falls to 0.5.

    Notes
    -----
    Removing a mean makes the estimate low on short lines: for noise
    smoothed by a Gaussian of sigma 1, "line" gives about 1.2, 1.5 and 1.6
    on lines of 12, 35 and 70 samples instead of 1.67 ("mean": 1.4, 1.6,
    1.65). Use blocks of at least about 30 samples where possible.
    """
    region = np.asarray(region, dtype=float)
    if detrend not in ("line", "mean"):
        raise ValueError(f"detrend: expected 'line' or 'mean', got "
                         f"{detrend!r}")
    if axis is None:
        return np.array([noise_acf_halfwidth(region, k, detrend)
                         for k in range(region.ndim)])
    if detrend == "line":
        v = region - region.mean(axis=axis, keepdims=True)
    else:
        v = region - region.mean()
    n = v.shape[axis]
    f = np.fft.rfft(v, n=2*n, axis=axis)                 # zero-padded
    ac = np.fft.irfft(np.abs(f)**2, axis=axis)
    ac = np.take(ac, range(n), axis=axis)
    ac = ac.mean(axis=tuple(k for k in range(v.ndim) if k != axis))
    ac /= ac[0]
    j = int(np.argmax(ac < 0.5))
    if j == 0:
        return float(n)
    return float((j - 1) + (ac[j - 1] - 0.5)/(ac[j - 1] - ac[j]))


def noise_cell_size(halfwidths):
    """
    Return the number of elements per independent noise sample.

    Use with: real (noisy) data.

    Parameters
    ----------
    halfwidths : array_like
        Noise autocorrelation half widths [samples], one per axis, from
        noise_acf_halfwidth.

    Returns
    -------
    float
        prod(2*halfwidths), at least 1. A least-squares fit treats every
        element as independent; multiply its standard errors by
        sqrt(cell) when neighbouring elements share noise.
    """
    return float(max(1.0, np.prod(2.0*np.asarray(halfwidths, dtype=float))))


# ----------------------------------------------------------------------------
# Real (noisy) data: Gaussian fit to a compact feature
# ----------------------------------------------------------------------------
def feature_window(img, c, half=12, half_z=None):
    """
    Return the block of an image around a feature, and where it sits.

    Use with: real (noisy) data.

    Parameters
    ----------
    img : (nx, ny) or (nx, ny, nz) array_like
        Image or volume.
    c : (2,) array_like of int
        Feature position (ix, iy).
    half : int, optional
        Half-width in x and y [pixels]. Default is 12.
    half_z : int, optional
        Half-width in z around nz//2. Default keeps all of z.

    Returns
    -------
    window : ndarray
        img[ix - half:ix + half + 1, iy - half:iy + half + 1(, z range)].
    start : tuple of int
        Index of the window's first element in img.

    Raises
    ------
    ValueError
        If the window does not fit inside the image.
    """
    img = np.asarray(img)
    ix, iy = (int(round(v)) for v in c)
    start = [ix - half, iy - half]
    stop = [ix + half + 1, iy + half + 1]
    if img.ndim == 3:
        nz = img.shape[2]
        if half_z is None:
            start.append(0)
            stop.append(nz)
        else:
            start.append(nz//2 - half_z)
            stop.append(nz//2 + half_z + 1)
    if any(a < 0 for a in start) or any(b > n for b, n in zip(stop,
                                                               img.shape)):
        raise ValueError(f"window {start} to {stop} leaves image "
                         f"{img.shape}; move c or reduce half")
    sl = tuple(slice(a, b) for a, b in zip(start, stop))
    return img[sl], tuple(start)


def _feature_model(ndim, model):
    """Return the parameter names and model function for a feature fit."""
    if ndim == 2:
        names = {"xy_z": ("amp", "x0", "y0", "sigma_xy", "bg"),
                 "ortho": ("amp", "x0", "y0", "sigma_x", "sigma_y", "bg")}
    else:
        names = {"xy_z": ("amp", "x0", "y0", "z0", "sigma_xy", "sigma_z",
                          "bg"),
                 "ortho": ("amp", "x0", "y0", "z0", "sigma_x", "sigma_y",
                           "sigma_z", "bg")}
    if model not in names:
        raise ValueError(f"model: expected 'xy_z' or 'ortho', got {model!r}")
    names = names[model]

    def f(coords, *p):
        amp, mu, bg = p[0], p[1:1 + ndim], p[-1]
        sig = p[1 + ndim:-1]
        if model == "xy_z":                       # one sigma for x and y
            sig = (sig[0], sig[0]) + tuple(sig[1:])
        arg = sum((x - m)**2/(2*s**2) for x, m, s in zip(coords, mu, sig))
        return amp*np.exp(-arg) + bg

    return names, f


def fit_feature_gaussian(img, c, half=12, half_z=None, d_vox=1.0,
                         model="xy_z", cell=1.0):
    """
    Fit an axis-aligned Gaussian plus a constant background to a feature.

    Use with: real (noisy) data, such as a small particle in a
    reconstruction. For noiseless simulated impulses with no background,
    vir.image.psf.fit_gaussian_2d and fit_gaussian_3d fit a rotated
    Gaussian instead.

    Parameters
    ----------
    img : (nx, ny) or (nx, ny, nz) array_like
        Image or volume containing the feature.
    c : (2,) array_like of int
        Approximate feature position (ix, iy), e.g. from find_feature.
    half : int, optional
        Half-width of the fitted window in x and y [pixels]. Default 12.
    half_z : int, optional
        Half-width in z around nz//2. Default fits all of z.
    d_vox : float or array_like, optional
        Element size per axis [length]; positions and widths are returned
        in these units. Default is 1 (index units).
    model : {"xy_z", "ortho"}, optional
        "xy_z" (default): one sigma for x and y and, in 3-D, one for z.
        "ortho": a sigma per axis.
    cell : float, optional
        Elements per independent noise sample (noise_cell_size); the
        standard errors are multiplied by sqrt(cell). Default is 1.

    Returns
    -------
    params : ndarray
        Fitted values, in the order of names.
    err : ndarray
        Standard errors from the fit covariance, times sqrt(cell).
    names : tuple of str
        ("amp", "x0", "y0", ["z0",] "sigma_xy" or "sigma_x", "sigma_y",
        ["sigma_z",] "bg"). Positions are measured from element 0 of img,
        x0 = ix*dx; sigmas are the observed widths (object times PSF).

    Raises
    ------
    ValueError
        If img is not 2-D or 3-D, the model is unknown or the window does
        not fit inside the image.

    Notes
    -----
    Each volume gets its own centre, so shifts between volumes do not bias
    the widths, and the background term keeps a non-zero baseline from
    widening them. Fitting is bounded: the centre stays within half/2 of
    c in x and y and inside the window in z; sigmas stay between 0.3
    elements and half/2 (x, y) or the window length (z).
    """
    img = np.asarray(img, dtype=float)
    if img.ndim not in (2, 3):
        raise ValueError(f"img: expected 2-D or 3-D, got shape {img.shape}")
    ndim = img.ndim
    d = np.broadcast_to(np.asarray(d_vox, dtype=float), (ndim,))
    names, f = _feature_model(ndim, model)

    w, start = feature_window(img, c, half, half_z)
    coords = [(start[k] + np.arange(w.shape[k]))*d[k] for k in range(ndim)]
    grid = np.meshgrid(*coords, indexing="ij")
    flat = np.array([g.ravel() for g in grid])

    bg0 = float(np.median(w))
    ctr = [coords[0][half], coords[1][half]]
    lo = [0.0, ctr[0] - half/2*d[0], ctr[1] - half/2*d[1]]
    hi = [np.inf, ctr[0] + half/2*d[0], ctr[1] + half/2*d[1]]
    p0 = [float(w.max()) - bg0] + ctr
    if ndim == 3:
        # z start: peak of the smoothed profile through the centre
        prof = w[half - 2:half + 3, half - 2:half + 3].mean(axis=(0, 1))
        p0.append(float(coords[2][np.argmax(gaussian_filter1d(prof, 5))]))
        lo.append(float(coords[2][0]))
        hi.append(float(coords[2][-1]))
    n_sig = len(names) - len(p0) - 1
    sig_axes = ([0] if model == "xy_z" else [0, 1])
    if ndim == 3:
        sig_axes.append(2)
    for k in sig_axes[:n_sig]:
        span = w.shape[k]*d[k]
        p0.append(1.5*d[k])
        lo.append(0.3*d[k])
        hi.append(half/2*d[k] if k < 2 else span)
    p0.append(bg0)
    lo.append(-np.inf)
    hi.append(np.inf)
    p0 = np.clip(p0, np.nextafter(lo, np.inf), np.nextafter(hi, -np.inf))

    params, cov = curve_fit(f, flat, w.ravel(), p0=p0, bounds=(lo, hi))
    err = np.sqrt(np.diag(cov))*np.sqrt(cell)
    return params, err, names


def blur_difference(sigma_a, err_a, sigma_b, err_b):
    """
    Return the extra blur of b relative to a, sigma_b^2 - sigma_a^2.

    Use with: simulated or real data.

    Parameters
    ----------
    sigma_a, err_a, sigma_b, err_b : float or array_like
        Observed Gaussian widths of the same object in two images and their
        standard errors (e.g. from fit_feature_gaussian).

    Returns
    -------
    d_sigma2 : float or ndarray
        sigma_b^2 - sigma_a^2: positive when b is blurrier. Widths add in
        quadrature, so the object's own size cancels and this is the
        variance of the extra blur.
    err : float or ndarray
        Its standard error, 2*hypot(sigma_b*err_b, sigma_a*err_a).

    Notes
    -----
    A difference is significant when |d_sigma2| > 2*err; the smallest
    extra blur the data can detect has sigma of about sqrt(2*err).
    """
    sa, sb = np.asarray(sigma_a, float), np.asarray(sigma_b, float)
    ea, eb = np.asarray(err_a, float), np.asarray(err_b, float)
    d2 = sb**2 - sa**2
    e2 = 2.0*np.hypot(sb*eb, sa*ea)
    if d2.ndim == 0:
        return float(d2), float(e2)
    return d2, e2


# ----------------------------------------------------------------------------
# Real (noisy) data: a whole feature analysis, profiles and comparisons
# ----------------------------------------------------------------------------
def _fit_sigmas(fit, ndim):
    """Return the fitted sigma per axis of a result (either model)."""
    sx = fit.get("sigma_x", fit.get("sigma_xy"))
    sy = fit.get("sigma_y", fit.get("sigma_xy"))
    return (sx, sy, fit["sigma_z"])[:ndim]


def fit_width_keys(fit):
    """
    Return the width names of a fit result: ("xy", "z") or ("x", "y",
    "z") in 3-D, ("xy",) or ("x", "y") in 2-D.

    Use with: simulated or real data.
    """
    return tuple(k[len("sigma_"):] for k in fit if k.startswith("sigma_"))


def analyse_feature(img, c=None, d_vox=1.0, half=12, keep_out=15,
                    model="xy_z"):
    """
    Fit a compact feature and measure the noise around it.

    The steps of a resolution comparison for one image: find the feature
    (unless c is given), the noise away from it, the noise correlation
    half-widths and cell size, then a Gaussian fit whose errors are scaled
    by the cell size.

    Use with: real (noisy) data.

    Parameters
    ----------
    img : (nx, ny) or (nx, ny, nz) array_like
        Image or volume containing one compact feature.
    c : (2,) array_like of int, optional
        Feature position (ix, iy). Default is find_feature(img).
    d_vox : float or array_like, optional
        Element size per axis [length]; positions, widths and
        correlation half-widths are in these units. Default is 1.
    half : int, optional
        Half-width of the fitted window in x and y [pixels]. Default 12.
    keep_out : int, optional
        Pixels around the feature (in x and y) left out of the noise.
        Default is 15.
    model : {"xy_z", "ortho"}, optional
        As in fit_feature_gaussian. Default is "xy_z".

    Returns
    -------
    fit : dict
        The fitted values by name (amp, x0, y0, [z0,] sigma_..., bg),
        their errors err_<name>, and cx, cy (the window centre), noise
        (standard deviation away from the feature), cnr (amp/noise),
        acf_halfwidth (per axis), cell (elements per independent noise
        sample).
    """
    img = np.asarray(img, dtype=np.float64)
    d = np.broadcast_to(np.asarray(d_vox, dtype=float), (img.ndim,))
    from vir.image.masks import box_mask
    c = tuple(int(v) for v in (c if c is not None else find_feature(img)))
    noise = noise_std(img, box_mask(img.shape[:2], c, keep_out))
    hw = np.asarray(noise_acf_halfwidth(noise_region(img, c,
                                                     keep_out=keep_out)))
    cell = noise_cell_size(hw)
    params, err, names = fit_feature_gaussian(img, c, half=half, d_vox=d,
                                              model=model, cell=cell)
    fit = dict(zip(names, (float(p) for p in params)))
    fit.update({f"err_{k}": float(e) for k, e in zip(names, err)})
    fit.update(cx=c[0], cy=c[1], noise=float(noise),
               cnr=float(fit["amp"]/noise),
               acf_halfwidth=tuple(float(h) for h in hw*d),
               cell=float(cell))
    return fit


def feature_profile(img, fit, axis, half=12, avg=None, d_vox=1.0,
                    n_model=400):
    """
    Return a profile through a fitted feature and the fitted model along
    it, averaged the same way, with positions measured from the fitted
    centre (so profiles of shifted images line up).

    Use with: real (noisy) data.

    Parameters
    ----------
    img : (nx, ny) or (nx, ny, nz) array_like
        The image that was fitted.
    fit : dict
        Result of analyse_feature for img.
    axis : int
        Axis of the profile (0 x, 1 y, 2 z).
    half : int, optional
        Half-width of the window in x and y, as fitted. Default is 12.
    avg : sequence of int, optional
        Half-width of the average across the profile, per axis (the entry
        of axis itself is ignored): the profile is the mean over
        2*avg + 1 elements around the fitted centre on each other axis.
        Default averages 5 slices in z for an x or y profile, and 3 x 3
        pixels in x and y for a z profile.
    d_vox : float or array_like, optional
        Element size per axis, as fitted. Default is 1.
    n_model : int, optional
        Samples of the model curve. Default is 400.

    Returns
    -------
    pos : (n,) ndarray
        Element positions along axis, from the fitted centre [length].
    prof : (n,) ndarray
        The averaged profile.
    pos_model : (n_model,) ndarray
        Positions of the model curve [length].
    model : (n_model,) ndarray
        The fitted Gaussian plus background, averaged over the same
        elements across the profile as prof.
    """
    img = np.asarray(img, dtype=float)
    ndim = img.ndim
    d = np.broadcast_to(np.asarray(d_vox, dtype=float), (ndim,))
    if avg is None:
        avg = (1, 1, 0) if axis == 2 else (0, 0, 2)
        avg = tuple(0 if k == axis else a for k, a in enumerate(avg))
    w, start = feature_window(img, (fit["cx"], fit["cy"]), half)
    mu = (fit["x0"], fit["y0"], fit.get("z0", 0.0))[:ndim]
    sig = _fit_sigmas(fit, ndim)

    index = []
    weight = 1.0
    for k in range(ndim):
        if k == axis:
            index.append(slice(None))
            continue
        a = int(avg[k])
        i_c = int(round(mu[k]/d[k])) - start[k]
        i_c = int(np.clip(i_c, a, w.shape[k] - 1 - a))
        index.append(slice(i_c - a, i_c + a + 1))
        off = (start[k] + np.arange(i_c - a, i_c + a + 1))*d[k] - mu[k]
        weight *= np.exp(-off**2/(2*sig[k]**2)).mean()
    others = tuple(k for k in range(ndim) if k != axis)
    prof = w[tuple(index)].mean(axis=others) if others else w
    pos = (start[axis] + np.arange(w.shape[axis]))*d[axis] - mu[axis]
    pos_model = np.linspace(pos[0], pos[-1], n_model)
    model = (fit["amp"]*weight*np.exp(-pos_model**2/(2*sig[axis]**2))
             + fit["bg"])
    return pos, np.asarray(prof), pos_model, model


def blur_pairs(fits, names=None):
    """
    Return the extra blur of every pair of images of the same feature.

    Use with: real (noisy) data.

    Parameters
    ----------
    fits : sequence of dict
        Results of analyse_feature (or any fit dicts with sigma_<key> and
        err_sigma_<key>), one per image, all with the same model.
    names : sequence of str, optional
        Image names. Default is "0", "1", ...

    Returns
    -------
    pairs : list of dict
        Per pair (a before b) and width key: a, b (names), axis (the
        key), d_sigma2 and err (blur_difference, positive when b is
        blurrier), significant (|d_sigma2| > 2 err) and detectable_sigma
        (sqrt(2 err), the smallest extra blur the data can detect).
    """
    names = [str(i) for i in range(len(fits))] if names is None else names
    out = []
    for i in range(len(fits)):
        for j in range(i + 1, len(fits)):
            a, b = fits[i], fits[j]
            for key in fit_width_keys(a):
                d2, e2 = blur_difference(a[f"sigma_{key}"],
                                         a[f"err_sigma_{key}"],
                                         b[f"sigma_{key}"],
                                         b[f"err_sigma_{key}"])
                out.append(dict(a=names[i], b=names[j], axis=key,
                                d_sigma2=d2, err=e2,
                                significant=bool(abs(d2) > 2*e2),
                                detectable_sigma=float(np.sqrt(2*e2))))
    return out
