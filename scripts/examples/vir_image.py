"""
Example: image analysis in vir.image (psf, resolution, polar, dering,
masks).

Run from a shell:

    python vir_image.py [OUT_DIR] [--show]

It writes two figures to OUT_DIR (default: ./figures) and checks the
numbers behind them, exiting with status 1 if a check fails.

    image.png
        top row      a simulated, noiseless impulse (a rotated, elliptical
                     Gaussian): its Gaussian fit, FWHM along the axes and
                     around the half-maximum contour with an ellipse fit,
                     and its MTF against the exact one
        bottom row   polar resampling (rings become lines), and ring
                     artefact removal (dering)
    image_real_data.png
        resolution in real (noisy) data: a small feature in two noisy
        volumes, one blurrier; fits with a background, noise correlation,
        and the extra blur sigma_b^2 - sigma_a^2 with its error, with and
        without the correction for noise that neighbouring voxels share

vir.image.resolution says in every docstring whether a function is for
simulated, noiseless impulses or for real, noisy data.

Images are img[ix, iy] on unit pixels, drawn by vt.plot_image with x
across and y up. Positions are in pixels from the image centre unless a
function says otherwise; angles are radians, counterclockwise from +x.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

import vir
import vt
from scipy.ndimage import gaussian_filter

from vir.image import dering, masks, polar, psf
from vir.image import resolution as res
from _example import Example

EX = Example(sys.argv[1:])
RNG = np.random.default_rng(5)
FWHM_PER_SIGMA = 2*np.sqrt(2*np.log(2))


def resolution_panels(axs):
    n = 61
    mu, sigma, theta = (2.0, -1.0), (5.0, 2.5), 0.5
    img = psf.gaussian_image_2d((n, n), mu, sigma, theta=theta, a=1.0)
    x_arr = vir.censpace(n)

    params, _ = psf.fit_gaussian_2d(x_arr, x_arr, img)
    ext = (x_arr[0] - 0.5, x_arr[-1] + 0.5, x_arr[0] - 0.5, x_arr[-1] + 0.5)
    vt.plot_image(img, ax=axs[0], ticks=True, extent=ext, cmap="magma",
                  xtitle="x", ytitle="y")
    # FWHM ellipse from the fit: semi-axes sigma*FWHM/2, turned by theta
    t = np.linspace(0, 2*np.pi, 200)
    a, b = params[2]*FWHM_PER_SIGMA/2, params[3]*FWHM_PER_SIGMA/2
    c, s = np.cos(params[4]), np.sin(params[4])
    axs[0].plot(params[0] + a*np.cos(t)*c - b*np.sin(t)*s,
                params[1] + a*np.cos(t)*s + b*np.sin(t)*c, "c-", lw=1,
                label="half max (fit)")
    axs[0].legend(fontsize=7, loc="lower right")
    axs[0].set_title("gaussian_image_2d(sigma=(5, 2.5), theta=0.5)\n"
                     "fit_gaussian_2d -> FWHM ellipse", fontsize=9)

    xc, yc = res.fwhm_contour_2d(img, 64)
    ell = res.fit_ellipse(xc, yc)
    ex, ey = res.ellipse_points(ell)
    axs[1].plot(xc, yc, ".", ms=3, label="fwhm_contour_2d")
    axs[1].plot(ex, ey, "k-", lw=1, label="fit_ellipse")
    fx, fy = res.fwhm_orth(img)
    axs[1].set_aspect("equal")
    axs[1].legend(fontsize=7)
    axs[1].set_xlabel("x [pixels, index units]")
    axs[1].set_ylabel("y")
    axs[1].set_title(f"half-max contour; fwhm_orth = ({fx:.2f}, {fy:.2f})"
                     f"\nfit_ellipse: a = {ell[2]:.2f}, b = {ell[3]:.2f}, "
                     f"theta = {ell[4]:.2f}", fontsize=9)

    sig_r = 2.0
    imp = psf.gaussian_image_2d((65, 65), sigma=(sig_r, sig_r), a=1.0)
    mtf, freq = res.mtf_radial(imp, offset=False, n_freq=256)
    exact = np.exp(-2*(np.pi*sig_r*freq)**2)
    axs[2].plot(freq, mtf, "b-", label="mtf_radial")
    axs[2].plot(freq, exact, "k:", label="exp(-2 pi^2 sigma^2 f^2)")
    axs[2].set_xlabel("frequency [cycles/pixel]")
    axs[2].set_ylabel("MTF")
    axs[2].legend(fontsize=7)
    axs[2].set_title(f"MTF of a round Gaussian, sigma = {sig_r:g}",
                     fontsize=9)

    EX.check("fit_gaussian_2d recovers (x, y, sigma_x, sigma_y, theta, a)",
             np.allclose(params, [*mu, *sigma, theta, 1.0], atol=1e-3))
    EX.check("fit_ellipse of the half-max contour: semi-axes sigma*1.177",
             np.allclose(ell[2:4], np.array(sigma)*FWHM_PER_SIGMA/2,
                         rtol=0.02))
    EX.check("fit_ellipse angle = theta (to 0.02 rad)",
             abs(ell[4] - theta) < 0.02)
    prof = psf.gaussian_image_1d(101, sigma=6.0, a=1.0)
    EX.check("fwhm_1d of a Gaussian = 2.355 sigma",
             np.isclose(res.fwhm_1d(prof), 6.0*FWHM_PER_SIGMA, rtol=1e-3))
    EX.check("mtf_radial matches the exact Gaussian MTF (0.01)",
             np.abs(mtf - exact)[freq < 0.3].max() < 0.01)


def polar_dering_panels(axs):
    n = 96
    r, _ = polar.polar_coords((n, n))
    x_arr = vir.censpace(n)
    X, Y = np.meshgrid(x_arr, x_arr, indexing="ij")
    obj = 100.0*(r < 40) + 30.0*((X - 12)**2 + (Y + 8)**2 < 64)
    rings = sum(8.0*(np.abs(r - rr) < 0.7) for rr in (12, 22, 31))
    noisy = obj + rings + RNG.normal(0, 2, obj.shape)
    ext = (-n/2, n/2, -n/2, n/2)

    img_pol = polar.cart_to_polar(noisy, 360, 48, r_max=48.0)
    vt.plot_image(img_pol, ax=axs[0], ticks=True, aspect="auto",
                  extent=(0, 360, -0.5, 47.5), xtitle="angle [deg]",
                  ytitle="radius [pixels]")
    axs[0].set_title("cart_to_polar(img, 360, 48): img_pol[i_ang, i_r]\n"
                     "rings become horizontal lines", fontsize=9)

    fixed, art = dering.dering(noisy, return_art=True)
    vt.plot_image(noisy, ax=axs[1], ticks=True, extent=ext, vmin=60,
                  vmax=150, xtitle="x", ytitle="y")
    axs[1].set_title("slice with three ring artefacts\n(window 60 to 150)",
                     fontsize=9)
    vt.plot_image(fixed, ax=axs[2], ticks=True, extent=ext, vmin=60,
                  vmax=150, xtitle="x", ytitle="y")
    axs[2].set_title("dering(img)", fontsize=9)

    inner = masks.circle_mask((n, n), r=38)
    err_before = np.abs(noisy - obj)[inner].mean()
    err_after = np.abs(fixed - obj)[inner].mean()
    EX.check(f"dering cuts the error inside the object ({err_before:.2f} "
             f"-> {err_after:.2f})", err_after < 0.6*err_before)
    EX.check("dering returns the artefact it removed",
             art.shape == noisy.shape)
    back = polar.polar_to_cart(polar.cart_to_polar(np.cos(r/5.0), 720, 64,
                                                   r_max=32.0), (n, n),
                               r_max=32.0)
    EX.check("polar round trip of a smooth image to 0.01",
             np.abs(back - np.cos(r/5.0))[r < 28].max() < 0.01)
    # mean over angle: each ring is a peak at its radius
    prof = img_pol.mean(axis=0)
    r_pol = np.arange(48)*48.0/48         # radius of column j: j*r_max/n_r
    peaks = [r_pol[np.argmax(np.where(np.abs(r_pol - rr) < 3, prof, -1e9))]
             for rr in (12, 22, 31)]
    EX.check("rings are lines in polar: peaks at radii 12, 22, 31",
             np.allclose(peaks, (12, 22, 31), atol=1.1))
    EX.check("circle_mask is symmetric and centred at (n - 1)/2",
             np.array_equal(inner, inner[::-1]) and inner[n//2, n//2])


def real_data_figure():
    # Two reconstructions of one small particle: b has extra blur in x, y
    # (sigma 1.0 px) and z (sigma 0.9), both have smoothed (correlated)
    # noise and a non-zero background
    shape, dz = (70, 72, 48), 0.25
    truth = {"a": (2.0, 1.2, (33.4, 30.6, 6.1)),
             "b": (np.hypot(2.0, 1.0), np.hypot(1.2, 0.9),
                   (33.9, 30.2, 5.8))}
    x, y, z = np.meshgrid(*(np.arange(n)*d for n, d in zip(shape,
                                                          (1, 1, dz))),
                          indexing="ij")
    vols, fits = {}, {}
    for name, (sxy, sz, mu) in truth.items():
        v = (np.exp(-((x - mu[0])**2 + (y - mu[1])**2)/(2*sxy**2)
                    - (z - mu[2])**2/(2*sz**2)) + 0.3)
        n = gaussian_filter(RNG.normal(size=shape), (1.2, 1.2, 2.5))
        vols[name] = v + n*0.025/n.std()
        c = res.find_feature(vols[name])
        hw = res.noise_acf_halfwidth(res.noise_region(vols[name], c))
        cell = res.noise_cell_size(hw)
        p, e, names = res.fit_feature_gaussian(vols[name], c,
                                               d_vox=(1, 1, dz), cell=cell)
        fits[name] = dict(zip(names, p)), dict(zip(names, e)), cell, hw, c

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3))
    fa, ea, cell_a, hw_a, c_a = fits["a"]
    k = int(round(fa["z0"]/dz))
    vt.plot_image(vols["a"][:, :, k], ax=axs[0], ticks=True, xtitle="x",
                  ytitle="y", extent=(-0.5, shape[0] - 0.5, -0.5,
                                      shape[1] - 0.5))
    h = 12
    axs[0].add_patch(plt.Rectangle((c_a[0] - h - 0.5, c_a[1] - h - 0.5),
                                   2*h + 1, 2*h + 1, fill=False,
                                   ec="tab:orange", lw=1.2))
    reg = res.noise_region(vols["a"][:, :, k], c_a)
    x0n = 0 if c_a[0] > shape[0]//2 else shape[0] - reg.shape[0]
    y0n = 0 if c_a[1] > shape[1]//2 else shape[1] - reg.shape[1]
    axs[0].add_patch(plt.Rectangle((x0n - 0.5, y0n - 0.5), reg.shape[0],
                                   reg.shape[1], fill=False, ec="tab:cyan",
                                   lw=1.2))
    axs[0].set_title("volume a, slice through the feature\norange: fit "
                     "window; cyan: noise block", fontsize=9)

    for i, name in enumerate(("a", "b")):
        f = fits[name][0]
        w, start = res.feature_window(vols[name], fits[name][4])
        yi = int(round(f["y0"] - start[1]))
        kk = int(round(f["z0"]/dz))
        xs = start[0] + np.arange(w.shape[0]) - f["x0"]
        vt.plot_lines(w[:, yi, kk], xs, marker=".", linestyle="",
                      color=[f"C{i}"], ax=axs[1])
        xf = np.linspace(xs[0], xs[-1], 300)
        dy = start[1] + yi - f["y0"]
        dzk = kk*dz - f["z0"]
        model = (f["amp"]*np.exp(-(xf**2 + dy**2)/(2*f["sigma_xy"]**2)
                                 - dzk**2/(2*f["sigma_z"]**2)) + f["bg"])
        vt.plot_lines(model, xf, color=[f"C{i}"], ax=axs[1], labels=[
            f"{name}: sigma_xy {f['sigma_xy']:.2f} +- "
            f"{fits[name][1]['sigma_xy']:.2f}"])
    vt.label_axes(axs[1], "x profiles with fit_feature_gaussian\n"
                  "(background fitted, centres free)", "x - x0 [px]",
                  "value")

    labels, d2s, e_scaled, e_raw, true_d2 = [], [], [], [], []
    for key, ti in (("xy", 0), ("z", 1)):
        d2, e2 = res.blur_difference(
            fits["a"][0][f"sigma_{key}"], fits["a"][1][f"sigma_{key}"],
            fits["b"][0][f"sigma_{key}"], fits["b"][1][f"sigma_{key}"])
        _, e2_raw = res.blur_difference(
            fits["a"][0][f"sigma_{key}"],
            fits["a"][1][f"sigma_{key}"]/np.sqrt(fits["a"][2]),
            fits["b"][0][f"sigma_{key}"],
            fits["b"][1][f"sigma_{key}"]/np.sqrt(fits["b"][2]))
        labels.append(key)
        d2s.append(d2)
        e_scaled.append(e2)
        e_raw.append(e2_raw)
        true_d2.append(truth["b"][ti]**2 - truth["a"][ti]**2)
    idx = np.arange(2.0)
    vt.plot_lines(true_d2, idx, marker="*", linestyle="", color=["k"],
                  labels=["true extra blur"], ax=axs[2])
    vt.plot_lines(d2s, idx - 0.1, err=2*np.array(e_raw), linestyle="",
                  color=["tab:red"], labels=["+-2 errors, raw covariance"],
                  ax=axs[2])
    vt.plot_lines(d2s, idx + 0.1, err=2*np.array(e_scaled), linestyle="",
                  color=["tab:blue"], ax=axs[2], labels=[
                      f"+-2 errors x sqrt(cell), cell = {cell_a:.0f}"])
    axs[2].set_xticks(idx, ["x, y [px^2]", "z [length^2]"])
    axs[2].set_xlim(-0.6, 1.6)
    vt.label_axes(axs[2], "blur_difference(a, b) = sigma_b^2 - sigma_a^2",
                  "", "sigma^2 difference")
    fig.tight_layout()
    EX.save(fig, "image_real_data.png")

    EX.check("find_feature finds the particle",
             np.allclose(c_a, (33, 31), atol=1))
    EX.check("noise_std (feature left out) is the added noise, 0.025",
             np.isclose(res.noise_std(vols["a"], masks.box_mask(
                 shape[:2], c_a, 15)), 0.025, rtol=0.05))
    EX.check("noise is correlated: half widths > 1 sample on every axis",
             np.all(hw_a > 1.0))
    for key, d2, e2, t in zip(labels, d2s, e_scaled, true_d2):
        EX.check(f"extra blur in {key} within 3 errors of the truth "
                 f"({d2:.2f} +- {e2:.2f} vs {t:.2f})", abs(d2 - t) < 3*e2)
        EX.check(f"extra blur in {key} is significant", abs(d2) > 2*e2)
    EX.check("raw covariance errors are smaller by sqrt(cell)",
             np.allclose(np.array(e_scaled)/np.array(e_raw),
                         np.sqrt(cell_a), rtol=0.1))


def main():
    fig, axs = plt.subplots(2, 3, figsize=(15, 9))
    resolution_panels(axs[0])
    polar_dering_panels(axs[1])
    fig.tight_layout()
    EX.save(fig, "image.png")
    real_data_figure()
    return EX.finish()


if __name__ == "__main__":
    sys.exit(main())
