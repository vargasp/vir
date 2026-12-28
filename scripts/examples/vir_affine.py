"""
Example: what vir.affine's matrices do to an image, drawn as figures.

Run from a shell:

    python vir_affine.py [OUT_DIR] [--show]

It writes three figures to OUT_DIR (default: ./figures) and checks, with
numbers, that each picture shows what the matrix says. It exits with
status 1 if a check fails, so scripts/run_examples.py can use it as a test.

    affine_2d.png      translation, rotation and scaling of a 2-D image,
                       about the corner and about the centre, and why the
                       order of a product matters
    affine_3d.png      rotating a volume about each axis (projections)
    homography.png     in-plane rotation, the two tilts, and scaling with a
                       translation, from homography_matrix

How to read the figures
-----------------------
vir indexes images as img[i0, i1] (img[ix, iy]), and vt.plot_image draws
them with i0 (x) to the right and i1 (y) up, so a positive in-plane angle
turns counterclockwise.

A matrix A maps input coordinates to output coordinates: the point
(i0, i1, 1) of the input lands at A @ (i0, i1, 1) in the output. To make
the output image, every output element looks back to where it came from,
inv(A) @ (j0, j1, 1), and samples the input there:

    coords = affine.index_coords(img.shape, homogeneous=True)
    out = affine.resample(img, np.linalg.inv(A) @ coords)

The dashed outlines in the figures are the input's outline mapped forward
with A; the warped image must sit inside them.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import center_of_mass

import vt
from vir import affine
from _example import Example

N = 48                                  # image size
C = (N - 1)/2.0                         # centre in index units
EX = Example(sys.argv[1:])
check = EX.check


# ----------------------------------------------------------------------------
# Test objects
# ----------------------------------------------------------------------------
def letter_f(n=N):
    """Return an n x n image of the letter F, upright with i1 up."""
    img = np.zeros((n, n))
    img[12:17, 8:40] = 1.0                       # stem, along i1
    img[12:34, 35:40] = 1.0                      # top arm, along i0
    img[12:28, 22:27] = 1.0                      # middle arm
    return img


def f_outline():
    """Return the outline of letter_f as (2, n) index coordinates."""
    i0 = [11.5, 33.5, 33.5, 16.5, 16.5, 27.5, 27.5, 16.5, 16.5, 11.5, 11.5]
    i1 = [39.5, 39.5, 34.5, 34.5, 26.5, 26.5, 21.5, 21.5, 7.5, 7.5, 39.5]
    return np.array([i0, i1])


def warp(img, A, order=1):
    """Return img warped by the affine matrix A (input -> output)."""
    coords = affine.index_coords(img.shape, homogeneous=True)
    return affine.resample(img, np.linalg.inv(A) @ coords, order=order)


def map_points(A, pts):
    """Return (k, n) points mapped by a rank-(k + 1) matrix A."""
    pts_h = np.vstack([pts, np.ones(pts.shape[1])])
    out = np.asarray(A, dtype=float) @ pts_h
    return out[:-1]/out[-1]


# ----------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------
def show_img(ax, img, title, outline=None):
    """Draw img (i0 to the right, i1 up) and an optional outline."""
    n0, n1 = img.shape
    vt.plot_image(img, vmin=0.0, vmax=1.0, ax=ax, ticks=True,
                  extent=(-0.5, n0 - 0.5, -0.5, n1 - 0.5))
    if outline is not None:
        ax.plot(outline[0], outline[1], "--", color="tab:orange", lw=1.2)
    ax.plot(C, C, "+", color="tab:red", ms=8, mew=1.5)
    ax.set_xlim(-0.5, n0 - 0.5)
    ax.set_ylim(-0.5, n1 - 0.5)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([0, n0 - 1])
    ax.set_yticks([0, n1 - 1])
    ax.tick_params(labelsize=7)


def draw_axes_key(ax):
    """Mark the index origin and the directions of i0 and i1."""
    ax.annotate("", xy=(10, 0), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color="tab:cyan", lw=2))
    ax.annotate("", xy=(0, 10), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color="tab:cyan", lw=2))
    ax.text(11, 0.5, "i0", color="tab:cyan", fontsize=9)
    ax.text(0.8, 11, "i1", color="tab:cyan", fontsize=9)
    ax.text(C + 1.5, C - 3.5, "centre", color="tab:red", fontsize=7)


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def figure_2d():
    img = letter_f()
    outline = f_outline()
    com_in = np.array(center_of_mass(img))
    pt_c = (C, C)

    T = affine.translation_matrix((8.0, -5.0))
    R0 = affine.rotation_matrix(np.pi/6)                 # about index (0, 0)
    Rc = affine.rotation_matrix(np.pi/6, pt_c=pt_c)      # about the centre
    Sc = affine.scale_matrix((1.4, 0.7), pt_c=pt_c)
    panels = [
        ("input: img[i0, i1]", "input", np.identity(3)),
        ("translation_matrix((8, -5))", "translation", T),
        ("rotation_matrix(pi/6)\nabout index (0, 0)", "rotation about 0",
         R0),
        ("rotation_matrix(pi/6,\npt_c=centre)", "rotation about centre",
         Rc),
        ("scale_matrix((1.4, 0.7),\npt_c=centre)", "scaling", Sc),
        ("Rc @ T: translate,\nthen rotate", "Rc @ T", Rc @ T),
        ("T @ Rc: rotate,\nthen translate", "T @ Rc", T @ Rc),
        ("inv(Rc) @ Rc:\nround trip", "round trip", np.linalg.inv(Rc) @ Rc),
    ]

    fig, axs = plt.subplots(2, 4, figsize=(11, 6))
    for ax, (title, name, A) in zip(axs.ravel(), panels):
        out = warp(img, A)
        show_img(ax, out, title, outline=map_points(A, outline))

        # The picture agrees with the matrix: the centre of mass moves as
        # A says (skipped where part of the F leaves the image)
        stays_inside = np.all((map_points(A, outline) > -0.5)
                              & (map_points(A, outline) < N - 0.5))
        if stays_inside:
            com_out = np.array(center_of_mass(out))
            com_exp = map_points(A, com_in[:, None])[:, 0]
            check(f"2-D {name}: centre of mass at A @ com",
                  np.allclose(com_out, com_exp, atol=0.3))
    draw_axes_key(axs[0, 0])

    # A few facts the panels show, checked on points
    check("translation adds t to every point",
          np.allclose(map_points(T, outline), outline + [[8.0], [-5.0]]))
    check("rotation about the centre keeps the centre fixed",
          np.allclose(map_points(Rc, np.array([[C], [C]])), [[C], [C]],
                      atol=1e-4))
    check("positive angle turns +i0 towards +i1 (counterclockwise here)",
          np.allclose(map_points(R0, np.array([[1.0], [0.0]])),
                      [[np.cos(np.pi/6)], [np.sin(np.pi/6)]], atol=1e-6))
    check("Rc @ T differs from T @ Rc",
          not np.allclose(Rc @ T, T @ Rc, atol=1e-3))
    check("warp(img, A) equals warp_homography(img, A) for 2-D affine A",
          np.allclose(warp(img, Rc @ T),
                      affine.warp_homography(img, Rc @ T), atol=1e-5))
    check("round trip returns the input",
          np.allclose(warp(img, np.linalg.inv(Rc) @ Rc), img, atol=1e-5))

    fig.suptitle("vir.affine in 2-D: dashed = input outline mapped by A; "
                 "+ = image centre", fontsize=10)
    fig.tight_layout()
    EX.save(fig, "affine_2d.png")


def figure_3d():
    n = 40
    c = (n - 1)/2.0
    vol = np.zeros((n, n, n))
    vol[c_i(c):c_i(c) + 14, 18:22, 18:22] = 1.0     # rod along +i0
    vol[18:22, c_i(c):c_i(c) + 8, 18:22] = 0.6      # shorter rod along +i1
    vol[18:22, 18:22, c_i(c):c_i(c) + 4] = 0.3      # stub along +i2
    pt_c = (c, c, c)

    cases = [("input", np.identity(4))]
    for axis, name in enumerate(("i0", "i1", "i2")):
        ang = np.zeros(3)
        ang[axis] = np.pi/2
        cases.append((f"+90 deg about {name}",
                      affine.rotation_matrix(ang, pt_c=pt_c)))

    views = [(2, "i0", "i1"), (1, "i0", "i2"), (0, "i1", "i2")]
    fig, axs = plt.subplots(len(cases), 3, figsize=(7.5, 10))
    com_in = np.array(center_of_mass(vol))
    for row, (title, A) in enumerate(cases):
        out = warp(vol, A, order=0)
        for col, (k, h, v) in enumerate(views):
            ax = axs[row, col]
            mip = out.max(axis=k)
            ax.imshow(mip.T, origin="lower", cmap="magma", vmin=0, vmax=1,
                      interpolation="nearest")
            ax.set_xlabel(h, fontsize=8, labelpad=1)
            ax.set_ylabel(v, fontsize=8, labelpad=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"max along {['i0', 'i1', 'i2'][k]}",
                             fontsize=9)
        axs[row, 0].text(-0.45, 0.5, title, transform=axs[row, 0].transAxes,
                         rotation=90, va="center", ha="center", fontsize=9)

        com_out = np.array(center_of_mass(out))
        com_exp = map_points(A, com_in[:, None])[:, 0]
        check(f"3-D {title}: centre of mass at A @ com",
              np.allclose(com_out, com_exp, atol=0.6))

    # Right-handed: about i2, +i0 -> +i1; about i0, +i1 -> +i2;
    # about i1, +i2 -> +i0
    for axis, (a, b) in enumerate([(1, 2), (2, 0), (0, 1)]):
        ang = np.zeros(3)
        ang[axis] = np.pi/2
        v = np.zeros((3, 1))
        v[a] = 1.0
        w = np.zeros((3, 1))
        w[b] = 1.0
        # three angles and no centre give a 3 x 3 rotation (no translation)
        check(f"+90 deg about i{axis} takes +i{a} to +i{b}",
              np.allclose(affine.rotation_matrix(ang) @ v, w, atol=1e-6))

    fig.suptitle("Rotating a volume about its centre (bright rod: +i0, "
                 "medium: +i1, dim stub: +i2)", fontsize=9)
    fig.tight_layout()
    EX.save(fig, "affine_3d.png")


def c_i(c):
    """Return the integer index at or just above a centre value."""
    return int(np.ceil(c))


def figure_homography():
    img = letter_f()
    border = np.array([[-0.5, N - 0.5, N - 0.5, -0.5, -0.5],
                       [-0.5, -0.5, N - 0.5, N - 0.5, -0.5]])
    focal = 1.0/40.0                     # viewpoint 40 pixels away
    cases = [
        ("input", np.identity(3)),
        ("ang=(0, 0, pi/6):\nin-plane rotation",
         affine.homography_matrix(ang=np.pi/6, pt_c=C)),
        ("ang=(0.3, 0, 0):\ntilt about i0",
         affine.homography_matrix(ang=(0.3, 0.0, 0.0), pt_c=C,
                                  focal=focal)),
        ("ang=(0, 0.3, 0):\ntilt about i1",
         affine.homography_matrix(ang=(0.0, 0.3, 0.0), pt_c=C,
                                  focal=focal)),
        ("scale=0.7, t_vec=(6, -4)",
         affine.homography_matrix(t_vec=(6.0, -4.0), pt_c=C, scale=0.7)),
    ]

    fig, axs = plt.subplots(1, len(cases), figsize=(13, 3.2))
    for ax, (title, H) in zip(axs, cases):
        out = affine.warp_homography(img, H)
        show_img(ax, out, title, outline=map_points(H, f_outline()))
        b = map_points(H, border)
        ax.plot(b[0], b[1], ":", color="tab:cyan", lw=1)
        c_out = map_points(H, np.array([[C], [C]]))
        ax.plot(c_out[0], c_out[1], "x", color="tab:orange", ms=7, mew=1.5)

    H_rot = cases[1][1]
    check("in-plane homography = rotation_matrix about the centre",
          np.allclose(H_rot, affine.rotation_matrix(np.pi/6, pt_c=(C, C)),
                      atol=1e-6))
    check("in-plane homography warps like the affine rotation",
          np.allclose(affine.warp_homography(img, H_rot),
                      warp(img, affine.rotation_matrix(np.pi/6,
                                                       pt_c=(C, C))),
                      atol=1e-4))
    H_tilt = cases[2][1]
    check("a tilt is not affine (last row is not [0, 0, 1])",
          not np.allclose(H_tilt[2, :2], 0.0))
    # A tilt about i0 squeezes i1 on one side and stretches it on the
    # other: the F's top and bottom end up at different widths in i0
    pts = map_points(H_tilt, np.array([[11.5, 33.5, 11.5, 33.5],
                                       [39.5, 39.5, 7.5, 7.5]]))
    check("tilt about i0 changes widths along i1 (perspective)",
          abs(abs(pts[0, 1] - pts[0, 0]) - abs(pts[0, 3] - pts[0, 2])) > 1.0)
    # A small blob (an impulse can fall between samples where H shrinks)
    i0, i1 = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    blob = np.exp(-((i0 - 10.0)**2 + (i1 - 30.0)**2)/2.0)
    p = map_points(H_tilt, np.array([[10.0], [30.0]]))[:, 0]
    com = center_of_mass(affine.warp_homography(blob, H_tilt))
    check("a point warps to where H maps it (to within half a pixel)",
          np.allclose(com, p, atol=0.5))

    fig.suptitle("vir.affine.homography_matrix: dashed = F outline mapped "
                 "by H; dotted = image border mapped by H; + = pt_c; "
                 "x = where H puts pt_c (a tilt moves it)", fontsize=10)
    fig.tight_layout()
    EX.save(fig, "homography.png")


def main():
    figure_2d()
    figure_3d()
    figure_homography()
    return EX.finish()


if __name__ == "__main__":
    sys.exit(main())
