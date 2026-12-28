"""Tests for vir.image: psf, resolution, polar, dering and masks."""

import numpy as np
import pytest

import vir
from vir.image import dering, masks, polar, psf, resolution

RNG = np.random.default_rng(0)
FWHM_PER_SIGMA = 2*np.sqrt(2*np.log(2))


# ---- psf --------------------------------------------------------------------
def test_gaussian_images_are_ij_and_normalised():
    img = psf.gaussian_image_2d((61, 41), (3.0, -2.0), (4.0, 2.0))
    assert img.shape == (61, 41)
    assert img.sum() == pytest.approx(1.0, rel=1e-6)
    ix, iy = np.unravel_index(img.argmax(), img.shape)
    assert (ix - 30, iy - 20) == (3, -2)
    vol = psf.gaussian_image_3d((25, 23, 27), sigma=(2.0, 2.5, 3.0))
    assert vol.shape == (25, 23, 27)
    assert vol.sum() == pytest.approx(1.0, rel=1e-4)


def test_gaussian_fits_recover_parameters():
    x = vir.censpace(41, 0.5)
    y = vir.censpace(37, 0.5)
    X, Y = np.meshgrid(x, y, indexing='ij')
    true = (1.2, -0.8, 2.0, 1.0, 0.5, 3.0)
    params, _ = psf.fit_gaussian_2d(x, y, psf.gaussian_2d((X, Y), *true))
    assert np.allclose(params, true, atol=1e-6)

    g = vir.censpace(21)
    true3 = (0.5, -0.3, 0.2, 2.0, 3.0, 2.5, 0.0, 0.0, 0.0, 1.0)
    G = np.meshgrid(g, g, g, indexing='ij')
    params3, _ = psf.fit_gaussian_3d(g, g, g, psf.gaussian_3d(G, *true3))
    assert np.allclose(params3[:6], true3[:6], atol=1e-5)
    assert params3[9] == pytest.approx(1.0, abs=1e-6)


def test_lorentzian_width_sum_and_tail():
    k = psf.lorentzian_psf(4.0, 0.25, eps=1e-3)
    assert k.size % 2 == 1 and k.sum() == pytest.approx(1.0)
    assert k[0]/k.max() == pytest.approx(1e-3, rel=0.05)
    assert resolution.fwhm_1d(k)*0.25 == pytest.approx(4.0, rel=1e-3)
    k2 = psf.lorentzian_psf(4.0, (0.25, 0.5), ndim=2)
    assert k2.shape[0] > k2.shape[1] and k2.sum() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="ndim"):
        psf.lorentzian_psf(1.0, ndim=3)


def test_estimate_psf_recovers_a_circular_blur():
    sharp = RNG.random((32, 32)) + 1.0
    kern = np.zeros((32, 32))
    kern[15:18, 15:18] = psf.gaussian_image_2d((3, 3), sigma=(0.8, 0.8))
    kern /= kern.sum()
    blur = np.real(np.fft.ifft2(np.fft.fft2(sharp)
                                * np.fft.fft2(np.fft.ifftshift(kern))))
    est = psf.estimate_psf(sharp, blur, kernel_shape=(5, 5))
    assert np.allclose(est, kern[14:19, 14:19], atol=1e-10)


def test_moments_centroid_and_ellipsoid():
    imp = psf.gaussian_image_2d((31, 31), (2.0, -3.0), (2.0, 2.0), a=1.0)
    com, sigma, a = psf.impulse_moments(imp)
    assert np.allclose(com, (17.0, 12.0), atol=1e-6) and a == 1.0
    assert np.allclose(psf.centroid(imp), (2.0, -3.0), atol=1e-6)
    with pytest.raises(ValueError, match="d_pix"):
        psf.centroid(imp, (1.0, 1.0, 1.0))

    u = RNG.normal(size=(3, 300))
    u /= np.linalg.norm(u, axis=0)
    pts = u*np.array([[4.0], [2.0], [1.0]]) + np.array([[1.0], [-1.0], [2.0]])
    center, axes, _ = psf.ellipsoid_params(psf.fit_ellipsoid(*pts))
    assert np.allclose(center, (1, -1, 2)) and np.allclose(sorted(axes),
                                                            (1, 2, 4))


# ---- resolution -------------------------------------------------------------
def test_fwhm_of_gaussians():
    prof = psf.gaussian_image_1d(101, 0.3, 6.0, a=1.0)
    assert resolution.fwhm_1d(prof) == pytest.approx(6*FWHM_PER_SIGMA,
                                                     rel=2e-3)
    img = psf.gaussian_image_2d((81, 81), sigma=(5.0, 3.0), a=1.0)
    fx, fy = resolution.fwhm_orth(img)
    assert (fx, fy) == pytest.approx((5*FWHM_PER_SIGMA, 3*FWHM_PER_SIGMA),
                                     rel=5e-3)
    rot = resolution.fwhm_rotated(img, [0.0, np.pi/2])
    assert np.allclose(rot[1], rot[0][::-1], rtol=1e-2)


def test_fwhm_errors_and_noisy_edge():
    with pytest.raises(ValueError, match="multimodal"):
        resolution.fwhm_1d(np.array([0, 1, 0.2, 1, 0]))
    with pytest.raises(ValueError, match="more than one maximum"):
        resolution.fwhm_1d(np.array([0, 1, 1, 0]), allow_multiple_max=False)
    with pytest.raises(ValueError, match="fall below"):
        resolution.fwhm_edge(np.array([0.8, 0.9, 1.0]))
    # a bump below the half level beyond the crossing is ignored
    edge = np.array([0.0, 0.3, 0.2, 0.4, 0.6, 0.8, 1.0])
    assert resolution.fwhm_edge(edge) == pytest.approx(2.5)


def test_fwhm_contour_ellipse_and_radii():
    img = psf.gaussian_image_2d((81, 81), sigma=(6.0, 3.0), theta=0.0, a=1.0)
    x, y = resolution.fwhm_contour_2d(img, 12)
    xc, yc, a, b, theta = resolution.fit_ellipse(x, y)
    assert (a, b) == pytest.approx((3*FWHM_PER_SIGMA, 1.5*FWHM_PER_SIGMA),
                                   rel=0.02)
    assert (xc, yc) == pytest.approx((40.0, 40.0), abs=0.05)

    vol = psf.gaussian_image_3d((41, 41, 41), sigma=(4.0, 4.0, 4.0), a=1.0)
    r_arr, (az, el) = resolution.fwhm_radii(vol, 64)
    assert np.allclose(r_arr, 2*FWHM_PER_SIGMA, rtol=0.02)
    r = 2*FWHM_PER_SIGMA
    assert resolution.fwhm_surface_area(vol, 256) == pytest.approx(
        4*np.pi*r*r, rel=0.03)


def test_peak_center_and_profiles():
    img = psf.gaussian_image_2d((41, 41), (0.3, -0.2), (0.8, 0.8), a=1.0)
    assert np.allclose(resolution.peak_center(img), (20.3, 19.8), atol=0.1)
    assert np.allclose(resolution.peak_center(img, "com"), (20.3, 19.8),
                       atol=0.1)
    assert resolution.peak_center(img, "max") == (20.0, 20.0)
    with pytest.raises(ValueError, match="method"):
        resolution.peak_center(img, "mean")
    ramp = np.add.outer(np.arange(10.0), np.zeros(10))
    prof = resolution.line_profiles(ramp, [[1.0, 2.0]], [[7.0, 2.0]], 0.5)
    assert np.allclose(prof[0], np.arange(1, 7.5, 0.5))
    padded = resolution.pad_to_peak(np.pad(img, ((4, 0), (0, 6))))
    ic = np.unravel_index(padded.argmax(), padded.shape)
    assert ic == tuple((n - 1)//2 for n in padded.shape)


def test_mtf_of_gaussian():
    sigma = 1.5
    img = psf.gaussian_image_2d((65, 65), sigma=(sigma, sigma), a=1.0)
    mtf, freq = resolution.mtf_radial(img, offset=False, n_freq=256)
    ref = np.exp(-2*np.pi**2*sigma**2*freq**2)
    keep = freq < 0.25
    assert mtf[0] == 1.0 and np.allclose(mtf[keep], ref[keep], atol=0.01)


# ---- polar, dering, masks ---------------------------------------------------
def test_polar_coords_and_circle_values():
    r, ang = polar.polar_coords((5, 5), 2.0)
    assert r[2, 2] == 0 and r[4, 2] == 4.0 and ang[2, 4] == pytest.approx(
        np.pi/2)
    img = np.full((20, 20), 3.0)
    assert np.allclose(polar.values_on_circle(img, 5.0), 3.0)
    assert np.all(np.isnan(polar.values_on_circle(img, 30.0)))


def test_polar_round_trip_of_smooth_image():
    r, _ = polar.polar_coords((64, 64))
    img = np.cos(r/5.0)
    img_pol = polar.cart_to_polar(img, 720, 64, r_max=32.0)
    back = polar.polar_to_cart(img_pol, img.shape, r_max=32.0)
    inner = r < 28
    assert np.abs(back - img)[inner].max() < 0.01


def test_dering_removes_rings_and_keeps_clean_images():
    r, _ = polar.polar_coords((96, 96))
    obj = (r < 40)*100.0
    rings = sum(8.0*(np.abs(r - rr) < 0.7) for rr in (12, 22, 31))
    noisy = obj + rings + RNG.normal(0, 2, obj.shape)
    fixed, art = dering.dering(noisy, return_art=True)
    inner = r < 38
    assert (np.abs(fixed - obj)[inner].mean()
            < 0.6*np.abs(noisy - obj)[inner].mean())
    assert art.shape == noisy.shape
    clean = obj + RNG.normal(0, 2, obj.shape)
    assert np.abs(dering.dering(clean) - clean)[inner].mean() < 1.0
    with pytest.raises(ValueError, match="axis"):
        dering.polar_median_filter(np.zeros((8, 8)), 3, 2)


def test_sphere_mask():
    m = masks.sphere_mask((11, 11, 11), 3.0)
    assert m[5, 5, 5] and m[8, 5, 5] and not m[9, 5, 5]
    assert m.sum() == pytest.approx(4/3*np.pi*27, rel=0.15)


# ---- edges ------------------------------------------------------------
def test_filter_sobel_on_ramp():
    from vir.image.resolution import filter_sobel
    img = np.add.outer(2.0*np.arange(10), 0.5*np.arange(12))
    g0, g1 = filter_sobel(img, magnitude=False)
    # Sobel = central difference (2 x slope) times smoothing weights (4)
    assert np.allclose(g0[1:-1, 1:-1], 16.0)
    assert np.allclose(g1[1:-1, 1:-1], 4.0)
    mag = filter_sobel(img)
    assert np.allclose(mag[1:-1, 1:-1], np.hypot(16.0, 4.0))


def test_filter_sobel_3d_magnitude():
    from vir.image.resolution import filter_sobel
    img = np.add.outer(np.add.outer(np.arange(6.0), np.zeros(7)),
                       np.arange(8.0))
    mag = filter_sobel(img)
    # slopes (1, 0, 1); 3-D smoothing weights sum to 16
    assert mag.shape == img.shape
    assert np.allclose(mag[1:-1, 1:-1, 1:-1], 32.0*np.sqrt(2.0))

