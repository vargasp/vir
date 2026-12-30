# vir migration notes

This file lists every change made in the 2026 reset of vir, one section per
old module. Each section has a table of old and new names and arguments,
then the **behaviour changes**: changes that alter results without raising
an error (bug fixes, unit or axis changes, new defaults). Read those first.

No compatibility aliases are kept: an old name raises `AttributeError` or
`ImportError`, and this file says what replaces it.

## The changes most likely to affect your results

These change numbers without raising an error. Each is explained in its
section below.

- **3-D sinograms are `(na, nv, nu)`** (view, row, column): each view is
  a detector frame as a camera stores it, the order of tomopy and of
  ASTRA's frames. The old sinogram, calibration and helical code used
  this order already, so its arrays and stored calibrations carry over
  unchanged. **The old projectors and analytic sinograms used
  `(na, nu, nv)`**: swap the last two axes of their results
  (`np.swapaxes(old, -1, -2)`). The square (four-sided translational)
  geometry left vir for the EGP project; vir keeps one side of it, the
  line geometry `(nsrc_p, nsrc_z, nv, nu)` (see
  [Square geometry -> line geometry](#square-geometry---line-geometry-and-the-egp-project)).
- **Images index as `[ix, iy]` (and `[ix, iy, iz]`)**: Gaussian images,
  polar coordinate maps, `polyfit2d` coefficients and voxelised phantoms
  used `[iy, ix]` in places. Transpose old results to compare.
- **Angles are radians** everywhere, including `fwhm_rotated` and
  `fwhm_contour_2d`, which took degrees.
- **Circle masks are centred at `((nx - 1)/2, (ny - 1)/2)`**, the image
  centre, instead of `(nx/2, ny/2)`.
- **vir reads and writes no files**: file reading moved to `vt`, spectra
  and attenuation data to `xcompy`, project data (Derenzo table, Toshiba
  materials, Accuray and Diamond spectra) out of the library.
- **Analytic sinograms use the vir.proj angle convention** (old view
  angle `view` is `pi - view`), and the 3-D sphere sinogram no longer
  mirrors z.
- **Bug fixes that change output**: de-ringing, the Lorentzian kernel
  width, `estimate_psf` cropping, the `mtf_radial` background, the
  `Scan.update_angles` z trajectory and others, each listed under its
  module.

## Calling

After `import vir`: core functions at the top level (`vir.rebin`), flat
modules one level down (`vir.analytic_geom.points_from_grid`,
`vir.acq.Scan`), and modules inside a folder two levels down
(`vir.image.masks.circle_mask`, `vir.proj.dd.dd_fp_par_2d`). Modules
load the first time they are used, so no further imports are needed.

Sections:

- [vir (core_funcs)](#vir-core_funcs---vircore-vircoords-viracq-virimagemasks)
- [vir.analytic_geom (renamed functions)](#viranalytic_geom-renamed-functions)
- [vir.affine_transforms](#viraffine_transforms---viraffine)
- [vir.comp_vision](#vircomp_vision---viraffine-virimageresolution)
- [vir.proj_geom](#virproj_geom---viracq)
- [vir.images and file reading in vir.sinogram](#virimages-and-file-reading-in-virsinogram---vt)
- [vir.processing spectra, beam hardening and line integrals](#virprocessing-spectra-beam-hardening-and-line-integrals---xcompy)
- [vir.sys_mat and vir.proj (rd, pd, dd, pf)](#virsys_mat-and-virproj-rd-pd-dd-pf---virproj)
- [vir.proj.analytic_sino](#virprojanalytic_sino)
- [Square geometry -> line geometry](#square-geometry---line-geometry-and-the-egp-project)
- [vir.intersection_sino](#virintersection_sino---virprojanalytic_sino)
- [vir.filtration](#virfiltration---virreconfiltration)
- [Fan-beam FBP in processing/](#fan-beam-fbp-in-processing---virreconfbp)
- [vir.iter (SIRT)](#viriter-sirt---virreconsirt)
- [vir.sinogram and vir.rot_cal](#virsinogram-and-virrot_cal---virsinorotation)
- [vir.sino_calibration](#virsino_calibration---virsinocalibration)
- [vir.trajectory](#virtrajectory---virsinohelical)
- [vir.psf and vir.blur](#virpsf-and-virblur---virimagepsf)
- [vir.fwhm and processing/image_analysis](#virfwhm-and-processingimage_analysis---virimageresolution-and-others)
- [processing/transformation and vir.dering](#processingtransformation-and-virdering---virimagepolar-virimagedering)
- [vir.phantoms](#virphantoms)
- [Archived, moved out and deleted files](#archived-moved-out-and-deleted-files)

---

## vir (core_funcs) -> vir.core, vir.coords, vir.acq, vir.image.masks

The core functions are still exported at the top level (`vir.censpace`);
everything else moved.

### Functions

| Old | New | Arguments |
| --- | --- | --- |
| `vir.np_array(v, d, dtype)` | `vir.as_vector(v, n, dtype)` | `d` -> `n` |
| `vir.censpace(n, d, c, dtype)` | `vir.censpace` | unchanged |
| `vir.boundspace(n, d, c, dtype)` | `vir.boundspace` | unchanged |
| `vir.rebin(a, shape)` | `vir.rebin` | unchanged |
| `vir.sample_circle(radius, samples)` | `vir.sample_circle(r, n)` | `radius` -> `r`, `samples` -> `n` |
| `vir.sample_sphere(radius, samples)` | `vir.sample_sphere(r, n)` | `radius` -> `r`, `samples` -> `n` |
| `vir.cart2circ(x, y)` | `vir.coords.cart_to_pol(x, y)` | unchanged |
| `vir.circ2cart(r, az)` | `vir.coords.pol_to_cart(r, az)` | unchanged |
| `vir.cart2sph(x, y, z)` | `vir.coords.cart_to_sph(x, y, z)` | unchanged |
| `vir.sph2cart(r, az, el)` | `vir.coords.sph_to_cart(r, az, el)` | unchanged |
| `vir.mask(image, radius, fill)` | `vir.image.masks.mask_outside_circle(img, r, c, fill)` | `image` -> `img`, `radius` -> `r`; new `c` (centre) |
| (none) | `vir.image.masks.circle_mask(shape, r, c)` | new: the boolean mask itself |

### `Grid3d` -> `vir.acq.Grid`

| Old | New |
| --- | --- |
| `Grid3d(nPixels, dPixels, origin, dtype)` | `Grid(shape, d, c, ndim=3)`; 2-D grids allowed; no `dtype` (always float64) |
| `nPixels`, `dPixels`, `origin` | `shape` (tuple); per axis `nx`, `dx`, `x_c` |
| `nX`, `nY`, `nZ` | `nx`, `ny`, `nz` |
| `dX`, `dY`, `dZ` | `dx`, `dy`, `dz`; `d_pix` when all equal |
| `oX`, `oY`, `oZ` | `x_c`, `y_c`, `z_c` |
| `X`, `Y`, `Z` | `x_arr`, `y_arr`, `z_arr` |
| `Xb`, `Yb`, `Zb` | `x_bnd_arr`, `y_bnd_arr`, `z_bnd_arr` |

### `Detector1d`, `Detector2d` -> `vir.acq.Detector`

One class: 1-D when `nv` is omitted, 2-D otherwise.

| Old | New |
| --- | --- |
| `Detector1d(nDets, dDet, src_iso, offset, det_lets)` | `Detector(nu=nDets, du=dDet, su=offset, nu_lets=det_lets)` |
| `Detector2d(nDets, dDet, src_iso, offset, det_lets)` | `Detector(nu, du, su, nv, dv, sv, nu_lets, nv_lets)`: width and height values passed separately |
| `nDets` / `nW`, `nH` | `nu`, `nv` |
| `dDet` / `dW`, `dH` | `du`, `dv` |
| `sDet` / `sW`, `sH` (a length) | `su`, `sv` (in bins; the length is `su*du`) |
| `Dets` / `W`, `H` | `u_arr`, `v_arr` |
| `nDet_lets` / `nW_lets`, `nH_lets` | `nu_lets`, `nv_lets` |
| `dDet_let` / `dW_let`, `dH_let` | `du_let`, `dv_let` |
| `Det_lets` / `W_lets`, `H_lets` (flat) | `u_lets_arr.ravel()`, `v_lets_arr.ravel()` |
| `Det2_lets` / `W2_lets`, `H2_lets` | `u_lets_arr`, `v_lets_arr` |
| (none) | `u_bnd_arr`, `v_bnd_arr`: bin edges |

Removed: `src_iso` (stored, never used; the scan holds `DSO`), and `X`, `Y`,
`Z`, `XX`, `YY`, `ZZ`, `center()`, `pairs()`. Those placed the detector in
the xz plane, unlike the vir.proj gantry; ray end points now come from
`vir.acq.ray_ends_circular`.

### `Source2d` -> removed

Use a `(3,)` array for the source position.

### `Geom` -> `vir.acq.Scan`

| Old | New |
| --- | --- |
| `Geom(nViews, coverage, angle0, pitch, endpoint, src_iso, src_det, fan_angle, zTran)` | `Scan(na, coverage, ang0, endpoint, DSO, DSD, fan_angle, pitch, collimation)` |
| `nViews` | `na` |
| `Views`, `dView` | `ang_arr`, `d_ang` |
| `angle0` | `ang0` |
| `nRotations`, `nAngles` | `n_rot`, `na_rot` |
| `src_iso`, `src_det` | `DSO`, `DSD` |
| `geom` (`"Fan beam"`, `"Parallel beam"`) | `kind` (`"fan"`, `"par"`) |
| `zTran` (detector rows per rotation); `pitch` (stored, unused) | `pitch*collimation` = travel per rotation. `pitch=zTran/nv, collimation=nv` gives the old values, in rows |
| `dZ`, `Z` | `dz`, `z_arr` |
| `updateViews(Views, dView, coverage, Z)` | `update_angles(ang_arr, d_ang, coverage, z_arr)` |
| `interpZ(intZ, angle, nRows, all_views)` | `interp_z(z_int, ang, v_arr, all_views)`: pass the row positions; `v_arr=vir.censpace(nRows)` gives the old behaviour |
| `bins(nBins)` | `u_arr(nu)` |
| `gammas(nGammas)` | `gamma_arr(n_gamma)` |

`interp_z` returns the same eight arrays in the same order, renamed:
`idxVp, dVp, idxR_Vp, dR_Vp, idxVn, dVn, idxR_Vn, dR_Vn` ->
`ia_next, dang_next, iv_next, dz_next, ia_prev, dang_prev, iv_prev, dz_prev`.

### Behaviour changes

- **`updateViews` -> `update_angles`:** the old method ignored its `dView`
  and `coverage` arguments, failed on a plain list, and kept the previous
  `dZ` and `nAngles`, so a helical z trajectory rebuilt for new angles was
  wrong (for example, 100 views over 2 rotations at `zTran=8` gave a z span
  of 24.75 rows instead of 15.84). The new method uses its arguments,
  accepts lists, and recomputes `dz`, `z_arr` and `na_rot`.
- **`mask` -> `mask_outside_circle`:** the circle is centred at
  `((nx - 1)/2, (ny - 1)/2)` instead of `(nx/2, ny/2)`, so a centred mask is
  symmetric; `fill` now sets the outside value (it was always 0).
- **`np_array` -> `as_vector`:** raises `ValueError` for more than one value
  but not `n` of them (it returned the wrong length silently); always 1-D.
- **`rebin`:** raises `ValueError` for a shape that does not divide the array.
- **`Geom.fov`:** was undefined for parallel beam; `Scan.fov` is `None`.
- **Views per rotation:** when the angle step does not divide 2*pi, a
  `warnings.warn` replaces the old `print`.

---

## vir.analytic_geom (renamed functions)

| Old | New | Arguments |
| --- | --- | --- |
| `broadcast_pts(X, Y, Z)` | `points_from_grid(x, y, z)` | lower-case |
| `pts_dist(Pts)` | `point_point_dist(pt0, pt1)` | pass `Pts[..., 0, :], Pts[..., 1, :]` |
| `line_pt_dist(L, p0)` | `line_point_dist(L, pt)` | `p0` -> `pt` |
| `parametric_line(p0, p1)` | `line_from_points(pt0, pt1)` | `p0, p1` -> `pt0, pt1` |
| `plane_params(p0, p1, p2)` | `plane_from_points(pt0, pt1, pt2)` | returns a unit normal (below) |
| `plane_line_inter(L, P)` | `line_plane_inter(L, P)` | unchanged |
| `sphere_line_inter(L, S)` | `line_sphere_inter(L, S)` | unchanged |
| `sphere_plane_inter(P, S)` | `plane_sphere_inter(P, S)` | `P` must have a unit normal |
| `sphere_plane_inter_dist(P, S)` -> `(r, d)` | `plane_sphere_inter_radius(P, S)` and `abs(plane_sphere_dist(P, S))` | radius is 0, not NaN, when they miss |
| `polygon_area(pB)` | `polygon_area(V)` | `pB` -> `V` |
| `polygon_solid_angle(verts, apex)` | `polygon_solid_angle(V, apex)` | `verts` -> `V` |
| `pyramid_sa(x, y, z)` | `polygon_solid_angle(np.stack([x, y, z], -1))` | |
| `sa_pyramid(angle1, angle2)` | `rect_pyramid_solid_angle(theta1, theta2)` | |
| `da_pyramid(apex, b1, b2, b3, b4)` (and `da_pyrmaid`) | `pyramid_apex_angles(apex, V)` | `V = np.stack([b1, b2, b3, b4], -2)` |
| `sa_cone(angle)` | `cone_solid_angle(theta)` | |
| `sa_ba_pym(pa, pb1, pb2, pb3, pb4, f)` -> `(Area, Eff_Area, SA1, SA2)` | `polygon_area(V)`, `pyramid_effective_area(pa, V)`, `pyramid_solid_angle(pa, V)`, `pyramid_solid_angle(pa, V, f)` | one function per quantity |
| `rect_solid_angle`, `rect_projected_solid_angle` | unchanged | |
| `parallel_rect_etendue(u1a, u2a, v1a, v2a, u1b, u2b, v1b, v2b, D, nodes)` | `rect_rect_etendue(x1a, x2a, y1a, y2a, x1b, x2b, y1b, y2b, z, n_nodes)` | `u`, `v` -> `x`, `y`; `D` -> `z`; `nodes` -> `n_nodes` |

New: `plane_normalize`, `plane_to_point_normal`, `plane_from_point_normal`,
`point_plane_dist`, `plane_sphere_dist`, `plane_sphere_inter_radius`,
`polygon_center`.

### Behaviour changes

- **Planes are in Hesse normal form:** `plane_from_points` returns a unit
  normal pointing the same way, so `n.x <= d` inside tests are unchanged
  but `d` is scaled. `plane_sphere_*` and `point_plane_dist` need unit
  normals: pass a general plane through `plane_normalize` first.
- **Shapes:** every function broadcasts over leading axes, and
  `plane_sphere_inter` no longer squeezes a `(1, 4)` result to `(4,)`.

---

## vir.affine_transforms -> vir.affine

| Old | New | Arguments |
| --- | --- | --- |
| `rankIdn(A, rank)` | `affine_to_rank(A, rank)` | unchanged |
| `transMat(coords, rank)` | `translation_matrix(t_vec, rank)` | `coords` -> `t_vec` |
| `rotateMat(angs, center, seq, extrinsic, rank)` | `rotation_matrix(ang, pt_c, seq, extrinsic, rank)` | `angs` -> `ang`, `center` -> `pt_c` |
| `scaleMat(scale, center, rank)` | `scale_matrix(scale, pt_c, rank)` | `center` -> `pt_c` |
| `coords_array(shape, ones)` | `index_coords(shape, homogeneous)` | `ones` -> `homogeneous` |
| `coords_transform(arr, coords)` | `resample(arr, coords, order=1)` | new `order` |

### Behaviour changes

- **`index_coords`:** works for 1-D shapes (`coords_array` failed) and
  raises `ValueError` for more than 3 dimensions (`coords_array` printed a
  message, then failed).
- **`rotation_matrix` `extrinsic` now means what it says:** the old
  `rotateMat(extrinsic=True)` (its default) passed an upper-case sequence
  to SciPy, which SciPy reads as intrinsic rotations, and `False` gave
  extrinsic ones. The default is now `extrinsic=False`, so calls that
  leave it out give the same matrix as before (calibration results are
  unchanged); a call that passed `extrinsic` explicitly needs the opposite
  value. `seq` may be either case.
- **`scale_matrix` with `rank`:** a `rank` larger than k + 1 now pads with
  the identity, as `translation_matrix` does; `scaleMat` raised a
  `ValueError` (mismatched matrix sizes).
- **`scale_matrix` returns float32**, like the other affine matrices
  (`scaleMat` returned float64).

---

## vir.comp_vision -> vir.affine, vir.image.resolution

The prototype `comp_vision.py` is not a module any more: its finished
functions joined `vir.affine` and `vir.image.resolution`, scikit-image is
no longer needed, and the OpenCV drafts moved out.

| Old | New | Arguments |
| --- | --- | --- |
| `hmat(t, theta, phi, psi, c, s, f)` | `vir.affine.homography_matrix(t_vec, ang, pt_c, scale, focal)` | `t` -> `t_vec`; `(phi, psi, theta)` -> `ang` (see below); `c` -> `pt_c`; `s` -> `scale`; `f` -> `focal` |
| `warp(img, mat)` | `vir.affine.warp_homography(img, H, order=1, cval=0.0)` | `mat` -> `H`; new `order`, `cval` |
| `sobel2d(img, mag)` | `vir.image.resolution.filter_sobel(img, magnitude)` | `mag` -> `magnitude`; any number of dimensions |
| `hmat4` | removed: unfinished (marked not implemented, printed its matrices) | |
| `homgraphy_mat`, `homgraphy_ma2t` (commented out) | `moved_out/comp_vision/feature_homography.py`: `homography_from_features`, `draw_feature_matches` (need OpenCV) | unchanged |

### Behaviour changes

- **Coordinates are (i0, i1), not (column, row):** homographies act on
  array index order, like every image in vir. An old matrix `M` is
  `P @ M @ P` in the new convention, where
  `P = [[0, 1, 0], [1, 0, 0], [0, 0, 1]]`. `warp(img, M)` equals
  `warp_homography(img, P @ M @ P)` to 1e-14.
- **Angles are radians, and named by the new axes:** `ang = (ang0, ang1,
  ang2)` rotates about axis 0, axis 1 and the axis out of the image, in
  that order about fixed axes (`hmat` used degrees, despite its
  docstring). Swapping the axes reverses each rotation's sense, so with at
  most one tilt `hmat(theta, phi, psi)` is
  `ang = -np.radians((phi, psi, theta))`; with both tilts the order of the
  two tilts differs as well.
- **`pt_c` and `t_vec` are in pixels:** `hmat` subtracted `c` and added
  `t` after scaling by `f`, so its centre was really at `c/f` and its
  translation `t/f`. Old `(c, t, f)` is new `pt_c = c/f`, `t_vec = t/f`,
  with `focal` in (axis 0, axis 1) order (old `f` was (column, row)).
  Without `f` nothing changes.
- **`warp_homography` keeps values:** integer images return floats with
  the same values; scikit-image's `warp` rescaled integer images to
  [0, 1]. For float images the results are identical.

---

## vir.proj_geom -> vir.acq

| Old | New | Arguments |
| --- | --- | --- |
| `geom_square(BinsX, distY, Angs)` | EGP `egp.libraries.square_geom.ray_ends_square(u_arr, dist, ang_arr, reach=5.0)` | same output |
| `geom_circular(DetsY, Views, geom, src_iso, det_iso, DetsZ)` | `ray_ends_circular(u_arr, ang_arr, kind, DSO, DSD, v_arr)` | `geom` -> `kind`; `src_iso` -> `DSO`; `det_iso` -> `DSD - DSO`; `DetsZ` -> `v_arr` |

### Behaviour changes

- **Fan and cone rays follow the vir.proj gantry:** the source now sits at
  `DSO*(cos ang, sin ang, 0)`, where `geom_circular` put it at
  `-src_iso*(cos ang, sin ang, 0)`. The new ray at `(ang, u)` is the old ray
  at `(ang + pi, -u)`. Parallel rays are unchanged.
- With `v_arr`, the rays come in sinogram order, `(na, nv, nu, 3)` (were
  `(na, nu, nv, 3)`), and `u_arr` must be 1-D.

---

## vir.images and file reading in vir.sinogram -> vt

vir no longer reads or writes files or plots; these moved to vt (see
`vt/MIGRATION.md` for the details).

| Old | New |
| --- | --- |
| `vir.images.multiple_formatter` | `vt.multiple_formatter` |
| `vir.images.Multiple` | `vt.MultipleTicks` |
| `vir.sinogram.read_tiff_rows(infiles, rows, cols)` | `vt.read_tiff_rows(paths, rows, cols)` |
| `vir.sinogram.read_file(fname, dirs)` | `vt.read_tiff(Path(dirs)/fname)` |
| `vir.sinogram.reads_gains(...)` | removed: `vt.read_tiff` each gain file |

The rest of `vir.images` was a script and moves to `scripts/`. The rest of
`vir.sinogram` (centre of gravity and sine fitting) is rewritten in the
sino step.

---

## vir.processing spectra, beam hardening and line integrals -> xcompy

These modules moved to xcompy, which now holds everything that depends on
photon energy. The full tables and behaviour changes are in
`src/xcompy/MIGRATION.md`.

| Old | New |
|---|---|
| `vir.processing.spectrums` | `xcompy.spectrum` (`Spectrum`, `load_spectrum`) |
| `vir.processing.spectrums_examples` | removed (scratch script) |
| `vir.processing.beamhard` | `xcompy.beamhard` |
| `vir.processing.sino_tools` | `xcompy.line_ints` |
| `sino_tools.CreateViewsArray`, `CreateColsArray` | `vir.acq.Scan` |
| `data/Spectrums` Boone120kV, spec80/120/140 | `xcompy/data/spectra` |
| `data/Spectrums` Accuray, Diamond | moved to project folders |
| `data/Phantoms` Derenzo tables and figure | moved to project folders |

**Behaviour change:** `beamhard_coefs` no longer builds and projects its
own water phantom; pass the calibration path lengths (for example chord
lengths of a water cylinder from vir).

---

## vir.sys_mat and vir.proj (rd, pd, dd, pf) -> vir.proj

`vir.sys_mat` is gone; the projectors live in `vir.proj`. The numbers are
unchanged (every public function was compared with the original): only
names, the 3-D sinogram layout and the items below changed.

| Old | New | Arguments |
|---|---|---|
| `rd.aw_fp_par_2d`, `aw_bp_par_2d` | `vir.proj.rd.rd_fp_par_2d`, `rd_bp_par_2d` | unchanged |
| `rd.aw_fp_fan_2d`, `aw_bp_fan_2d` | `vir.proj.rd.rd_fp_fan_2d`, `rd_bp_fan_2d` | unchanged |
| `rd.aw_fp_cone_3d`, `aw_bp_cone_3d` | `vir.proj.rd.rd_fp_cone_3d`, `rd_bp_cone_3d` | unchanged |
| `rd.aw_fp_square`, `aw_bp_square`, `aw_p_square` | `vir.proj.rd.rd_fp_line`, `rd_bp_line`, called once per side (the square wrappers are in EGP) | see [Square geometry -> line geometry](#square-geometry---line-geometry-and-the-egp-project) |
| `rd.rd_p_2d`, `rd_p_cone_3d`, `rd_p_square` (kernels) | private `_rd_p_2d`, ... | use the public functions |
| `pd.pd_fp_*`, `pd_bp_*` | `vir.proj.pd.pd_fp_*`, `pd_bp_*` | unchanged |
| `pd.pd_p_2d`, `pd_p_cone_3d` (kernels) | private | use the public functions |
| `dd.dd_fp_par_2d` ... `dd_bp_cone_3d` | `vir.proj.dd.` same names | `dd_fp_cone_3d`: `sample` -> `upsample`; `dd_bp_cone_3d` gains `upsample` |
| `dd.dd_fp_square`, `dd_bp_square` | `vir.proj.dd.dd_fp_line`, `dd_bp_line`, once per side (square wrappers in EGP) | see [Square geometry -> line geometry](#square-geometry---line-geometry-and-the-egp-project) |
| `dd.dd_p_2d`, `dd_p_cone_3d` (kernels) | private | use the public functions |
| `dd.dd_fp_translational`, `dd_bp_translational` | `dd_fp_line`, `dd_bp_line` | |
| `dd.dd_fp_detector`, `dd_bp_detector`, `dd_valid_mask_detector`, `hist_to_dd`, `dd_to_hist`, `dd_fp_translational_det`, `dd_bp_translational_det` | EGP project, `egp.libraries.dd_detector` (wide sources and sourcelet masks are now `dd_fp_line` options) | unchanged |
| `pf.as_int32` | removed (unused) | |
| - | `pf.HAVE_NUMBA`, `pf.block_sum` | new |

### Behaviour changes

- **3-D sinograms are `(na, nv, nu)`** (were `(na, nu, nv)`) for
  `rd_fp_cone_3d`, `pd_fp_cone_3d`, `dd_fp_cone_3d` and the matching
  back projectors: `sino[ia]` is a detector frame, rows `v`, columns
  `u`. Convert old arrays with `np.swapaxes(old, 1, 2)`. The argument
  order `(nu, nv, du, dv, su, sv)` is unchanged.
- **The square geometry moved to EGP.** Side k of it is the line
  projector applied to `np.rot90(img, -k, axes=(0, 1))`; old results
  match to float32 rounding.
- `dd_bp_cone_3d(..., upsample=k)` is the adjoint of
  `dd_fp_cone_3d(..., upsample=k)`; the old back projector had no such
  option, so the pair was not adjoint when `sample != 1`.
- The EGP pyramid-detector projector keeps its own layout
  `(nsrc_p, nsrc_z, nv, nu, 4)` in EGP, so `hist_to_dd` still produces
  what it reads.

---

## vir.proj.analytic_sino

Shapes now come first, and the value inside a shape is the keyword `rho`
instead of an optional last element of the shape tuple. A shape tuple with
the value still attached raises an error on unpacking rather than giving a
wrong answer.

| Old | New | Arguments |
|---|---|---|
| `discretized_sphere_exact(s, nx, ny, nz, d_pix, ns)` | `vir.phantoms.voxelize_sphere(S, shape, d_pix, rho, n_quad)` | `s[4]` -> `rho`, `ns` -> `n_quad` |
| `discretized_sphere_approx(s, nx, ny, nz, d_pix)` | `vir.phantoms.voxelize_sphere(..., approx=True)` | |
| `discretized_circle_exact(s, nx, ny, d_pix, ns)` | `vir.phantoms.voxelize_circle(C, shape, d_pix, rho, n_quad)` | |
| `analytic_sino_sphere_gen(src, det, sphere, rho)` | `sphere_chords(S, pt_src, pt_trg, rho)` | shape first |
| `polyhedron_chords(src, det, planes, rho)` | `polyhedron_chords(P, pt_src, pt_trg, rho)` | shape first |
| `analytic_sino_circle_par(s, ang, u, du, n_sub)` | `circle_sino_par_2d(C, ang_arr, u_arr, du, n_sub, rho)` | |
| `analytic_sino_circle_fan(s, ang, u, DSO, DSD, du, n_sub)` | `circle_sino_fan_2d(C, ang_arr, u_arr, DSO, DSD, du, n_sub, rho)` | |
| `analytic_sino_sphere_cone(s, ang, u, v, DSO, DSD, du, dv, n_sub)` | `sphere_sino_cone_3d(S, ang_arr, u_arr, v_arr, DSO, DSD, du, dv, n_sub, rho)` | |
| `analytic_sino_sphere_square(s, ...)` | `sphere_sino_line(S, ...)` once per side (rotate the shape), square wrapper in EGP | see [Square geometry -> line geometry](#square-geometry---line-geometry-and-the-egp-project) |
| `analytic_sino_polyhedron_square(planes, ...)` | `polyhedron_sino_line(P, ...)` likewise | numba kernel, sourcelets and masks |
| `analytic_sino_polyhedron_cone(planes, ...)` | `polyhedron_sino_cone_3d(P, ...)` | |
| `analytic_sino_polyhedron_par(planes, ...)` | `polyhedron_sino_par_3d(P, ...)` | |
| `analytic_sino_polyhedron_gen(src, det, u_cnt, v_cnt, u_hat, v_hat, planes)` | `polyhedron_chords(P, pt_src, pt_det)` | build `pt_det` yourself |
| `analytic_sino_sphere_frustum_vol(src, det, u_bnd, v_bnd, u_hat, v_hat, sphere, rho, nodes)` | `sphere_frustum_volume(S, pt_src, det_c, u_bnd_arr, v_bnd_arr, u_hat, v_hat, rho, n_quad)` | |
| `analytic_sino_sphere`, `analytic_sino_sphere2` | `sphere_frustum_volume` | `center, radius` -> `S` |
| `analytic_sino_sphere_gen_vol(src, det, eu, ev, du, dv, sphere, src_size, src_nodes, det_nodes, rho)` | `sphere_mean_chords(S, pt_src, pt_det, u_hat, v_hat, du, dv, spot_size, n_spot, n_det, rho)` | |
| `analytic_sino_sphere_cone_vol(s, ang, u, v, DSO, DSD, det_nodes)` | `sphere_sino_cone_3d(..., n_sub=det_nodes)` | |
| `analytic_sino_polyhedron_gen_vol(src, det, u_bnd, v_bnd, u_hat, v_hat, planes)` | `polyhedron_frustum_volume(P, pt_src, det_c, u_bnd_arr, v_bnd_arr, u_hat, v_hat)` | |
| `analytic_sino_polyhedron_cone_vol(planes, ang, u_bnd, v_bnd, DSO, DSD)` | `polyhedron_volume_cone_3d(P, ang_arr, u_bnd_arr, v_bnd_arr, DSO, DSD)` | |
| `sphere_clip_volume(planes, center, radius, dirs, weights)` | `sphere_clip_volume(P, S, dirs, weights)` | |
| `cube_planes(center, side_lengths)` | `box_planes(pt_c, size)` | |
| `intersection_vertices(planes)` | `polyhedron_vertices(P)` | |
| `plane_from_pts(p0, p1, p2, reference_point)` | `vir.analytic_geom.plane_from_points`, then flip the sign if the reference point is outside | |
| `square_rays`, `detector_grid`, `detector_grid_quadrature`, `circular_detector_geometry`, `convex_polyhedron_volume`, `unique_vertices` | removed (private helpers or `n_sub`) | |
| `sphere_phantom_exact`, `analytic_circle_sino_par_2d`, `analytic_circle_sino_fan_2d`, `analytic_sphere_sino_cone_3d`, `analytic_sino_sphere_cone0`, `sphere_projection_gauss` (aliases) | removed; use the names above | |
| - | `ellipse_sino_par_2d`, `sphere_sino_par_3d`, `sphere_volume_cone_3d` | new |

### Behaviour changes

- 3-D sinograms (`sphere_sino_par_3d`, `sphere_sino_cone_3d`,
  `polyhedron_sino_par_3d`, `polyhedron_sino_cone_3d`) and frustum
  volumes (`sphere_volume_cone_3d`, `polyhedron_volume_cone_3d`) are
  `(na, nv, nu)` (were `(na, nu, nv)`); `sphere_frustum_volume` and
  `polyhedron_frustum_volume` return `(nv, nu)`, and
  `sphere_mean_chords` takes `pt_det` as `(nv, nu, 3)` and returns
  `(..., nv, nu)`.
- Line-geometry sinograms are `(nsrc_p, nsrc_z, nv, nu)`: one side of
  the old `(nsrc_p, nsrc_z, nv, nu, 4)`.

---

## vir.intersection_sino -> vir.proj.analytic_sino

The old functions used another view and detector convention. In the new
geometry an old view angle `view` is the new angle `pi - view`, with the
same detector coordinate (checked for both functions below).

| Old | New |
|---|---|
| `AnalyticSinoParSphere2D(S, view, xi)`, `S = (x0, y0, r, val)` | `circle_sino_par_2d((x0, y0, r), pi - view, xi, rho=val)` |
| `AnalyticSinoParSphere3D(S, Views, Rows, Cols)` | `sphere_sino_par_3d(S, pi - Views, Cols, Rows)`, same axes `(na, nv, nu)` |
| `AnalyticSinoParSphere(S, Views, Cols, Rows)` | one of the two above |
| `AnalyticSinoFanSphere(S, view, gammas, src_iso)` (curved detector) | `circle_sino_fan_2d(C, pi - view, DSD*tan(gamma), DSO, DSD)` |
| `AnalyticSinoParEllipse(E, view, xi)` (marked untested) | `ellipse_sino_par_2d((x0, y0, a, b, theta), ...)` |
| `AnalyticSino` (unfinished ellipse fan beam) | removed |
| `sphere_int_tot`, `sphere_int_proj1d`, `sphere_int_proj2d` | removed; use `sphere_frustum_volume` |
| `SpherePlaneIntersection(P, S)`, planes `A x + B y + C z + D = 0` | `vir.analytic_geom.plane_sphere_inter(plane_normalize([A, B, C, -D]), S)` |

### Behaviour changes

- **`AnalyticSinoParSphere3D` mirrored spheres in z.** It built its row
  planes for `A x + B y + C z + D = 0` but called `sphere_plane_inter`,
  which uses `= D`, so row `v` sampled z = -v. Old results equal
  `sphere_sino_par_3d(S, pi - view, cols, -rows)`; for spheres centred at
  z = 0 the error was invisible. `sphere_sino_par_3d` samples z = v.

---

## vir.filtration -> vir.recon.filtration

| Old | New | Arguments |
|---|---|---|
| `ramp_filter` | `vir.recon.filtration.ramp_filter` | new `curved` (equiangular kernel) |
| `window_filter` | `vir.recon.filtration.window_filter` | unchanged |
| `filter_sino(sino, du, filter_type, cutoff, real_space)` | `vir.recon.filtration.filter_sino` | new `sigma`, `curved` |
| `fan_ramp(nBins, dBin, cutoff, equispaced)` | `ramp_filter(nu, du, curved=True)` | different scale, see below |

### Behaviour changes

- `window_filter` raises `ValueError` for an unknown window before doing
  any work, and returns a copy for `"ramp"` (it returned the input).
- `filter_sino` passes `sigma` to the Gaussian window (it was ignored) and
  returns a copy for `filter_type=None`.
- `fan_ramp` returned a full spectrum with half the kernel and no `du`
  factor; `ramp_filter(curved=True)` uses the `ramp_filter` scale, and
  `vir.recon.fbp` applies the matching weights.

---

## Fan-beam FBP in processing/ -> vir.recon.fbp

`processing/reconstruction.py` (`fan_fbp`, `calc_geom_arrays`,
`cosine_weighting`, `mask_circle`) and the fan back projectors in
`processing/proj2.py` (`fan_backproject_hsieh`, `fan_backproject`) did not
run: they imported modules that no longer exist and called `filter_sino`
with old argument names. FBP is rewritten in the `vir.proj` geometry and
checked against analytic phantoms (values 1.0000 inside, 0 outside).

| Old | New |
|---|---|
| `fan_fbp(..., equispaced=False)` | `vir.recon.fbp.fbp_fan_2d(sino, ang_arr, img_shape, DSO, DSD, du, su, d_pix, filter_type, cutoff, curved=True)` |
| `fan_fbp(..., equispaced=True)` | `fbp_fan_2d(..., curved=False)` |
| `fan_backproject_hsieh`, `fan_backproject` | inside `fbp_fan_2d` |
| - | `fbp_par_2d`, `fdk_cone_3d` (new) |
| `calc_geom_arrays` | `vir.acq.Scan` (`ang_arr`, `u_arr`, `gamma_arr`) |
| `cosine_weighting` | inside `fbp_fan_2d` |
| `mask_circle` | `vir.image.masks.circle_mask` (not applied by FBP any more) |

### Behaviour changes

- Sinograms are `(na, nu)`, and `(na, nv, nu)` for FDK, in the
  `vir.proj` geometry (the old code took `(nViews, nRows, nCols)` in its
  own angle convention). A curved
  detector's `du` is the arc length at DSD, so bins are `du/DSD` apart in
  angle.
- The result is no longer multiplied by a circular mask.
- Fan beam and FDK need 2*pi coverage; less gives a warning (no
  short-scan weights).

---

## vir.iter (SIRT) -> vir.recon.sirt

| Old | New |
|---|---|
| `iter/sirt_dd.py`, `iter/sirt_numba.py`: `sirt(sino, W_sino, W_img, gem_prms, img_prms, src_prms, det_prms, srt_prms)` | `vir.recon.sirt.sirt(sino, fp, bp, img_shape, n_iter, lam, img0, sino_w, nonneg, callback)` |
| `fast_divide1`, `fast_divide2` | inside `sirt` |
| test blocks at the end of both files | EGP `scripts/sirt_square.py` |
| `iter/siddons.c`, `siddons.h` | `vir/deprecated/` (see [Archived, moved out and deleted files](#archived-moved-out-and-deleted-files)) |

`sirt` takes any forward projector and its adjoint, so a one-sided
line-geometry call becomes

```python
fp = lambda x: dd.dd_fp_line(x, nu, nv, src_p_arr, src_z_arr, DSO, DSD, **kw)
bp = lambda s: dd.dd_bp_line(s, img_shape, src_p_arr, src_z_arr, DSO, DSD,
                             norm=False, **kw)
img = sirt.sirt(sino, fp, bp, img_shape, n_iter=50, lam=1.0)
```

(the four-sided square version is in EGP, `egp.libraries.square_geom`).

and the weights `W_sino` and `W_img` are computed inside.

### Behaviour changes

- The old loop ran `iters - 1` iterations from 1e-5; `sirt` runs `n_iter`
  from 0 (pass `img0` to change it). With `n_iter = iters - 1` and
  `img0 = 1e-5` the iterates are the same.
- Bins with NaN in `sino`, or weight 0 in `sino_w`, are left out of both
  the update and the weights.

---

## vir.sinogram and vir.rot_cal -> vir.sino.rotation

All sinograms in `vir.sino` are `(na, nv, nu)`, the old
`(nViews, nRows, nCols)`, so old arrays pass unchanged. File reading from
`vir.sinogram` is in the vt section above.

| Old | New | Arguments |
|---|---|---|
| `sinogram.cog(sino)` | `center_of_gravity(sino, u_arr=None)` | bins on the last axis, as before |
| `sinogram.sine_wave` (cos), `rot_cal.sine_wave` (sin) | `cog_sine(ang, offset, amplitude, phase)` (cos) | |
| `sinogram.fit_sine_wave(sino, angs)` | `fit_cog_sine(sino, ang_arr, u_arr=None, ia=None)` | `ia` picks views (e.g. even ones) |
| `sinogram.plot_fit(sino, angs)` | removed: `vt.plot_lines(ang_arr, [cog, cog_sine(ang_arr, *params[:3])])` | |
| `sinogram.estimate_wobble(sino, angs)` | `estimate_wobble(sino, ang_arr, u_arr=None)` | |
| `sinogram.org_wave_properites`, `_org_wave_properites` | inside `estimate_wobble` | |
| `rot_cal.sinogram(arr, angles, acc_values, air_values, ...)` | `air_normalize(sino, n_air, n_skip, i0)`, then `fit_cog_sine`; centring: `shift_sino(sino, (nu - 1)/2 - offset)` | `arr` was `(nu, na)`; angles were degrees; `acc_values` -> `n_skip`, `air_values` -> `n_air` |
| `rot_cal.correct_rotation_axis(vol, max_error)` | `rotation_axis_errors(sino, ang_arr, max_error)`, `correct_rotation_axis(sino, ang_arr, max_error)` | `vol` was `(nu, nv, na)` |

### Behaviour changes

- **Positions are bin indices from 0.** `cog` returned index + 0.5 and
  `rot_cal.sinogram` index + 1, so offsets are 0.5 (or 1) lower than
  before for the same data.
- `fit_cog_sine` returns offset, amplitude, phase and err for 2-D input
  too (`fit_sine_wave` returned three values there), with amplitude >= 0
  and phase in [0, 2*pi). The curve is the same; the old fit could
  return the same curve with a negative amplitude or another phase.
  `rot_cal.sine_wave` used sin, so its phases were pi/2 higher.
- `estimate_wobble` returns `(nv, 3)` (was `(3, nRows)`), NaN for empty
  rows (was 0, which also entered the phase alignment) and no longer
  prints. It starts each fit at the angle of the largest cog, not at the
  largest angle; in the tests the results are the same.
- **`air_normalize` fixes a 10 % air error.** `rot_cal.sinogram` summed
  `air_values - 1` bins and divided by `air_values`, so the air was too
  low and every line integral about log(10/9) = 0.105 too low (default
  10). It also put the left and right air means at the first and last
  bin; they now sit at the centres of their regions, which removes a
  linear air variation exactly. An even number of bins is kept (the old
  code dropped the last one), and `n_air=0` needs `i0` (was 1e4).
- Centring now works: `rot_cal.sinogram(auto_center=True)` or `center=`
  crashed. `shift_sino` shifts by any fraction of a bin and fills with
  edge values.
- `correct_rotation_axis` is finished: the old function returned after
  the first slice. It shifts each view by its error to the nearest
  fraction of a bin (the old, commented-out code rounded to whole bins).

---

## vir.sino_calibration -> vir.sino.calibration

Every function gives the old result, on the same `(na, nv, nu)` array
with the same parameter values (checked against the old code), so stored
calibrations carry over. Matrices and centres are in the old
`(view, row, col)` = `(view, v, u)` index frame.

| Old | New |
|---|---|
| `forward_project_phantom_misalign(phantom, Views, transX, transY, transZ, angZx, angZy, centerZz, angAx, angAy, centerAz)` | `par_fp_misaligned(img, ang_arr, ax_shift=(x, y, z), ax_tilt=(angZx, angZy), ax_z, prec_tilt=(angAx, angAy), prec_z, z_arr)` |
| `forward_project_phantom_misalign(..., ret_phantom=True)` | `misaligned_volume(img, ang, ...)` |
| `add_detector_tilt_shift(sino3d, r, x)` | `tilt_shift_detector(sino, det_tilt, det_shift)` |
| `proj_orient_TM(r, x, center)` | `detector_matrices(r, x, pt_c)` |
| `precesion_TM(ang, phi, theta, center)` | `precession_matrices(ang, phi, theta, pt_c)` |
| `calib_det_orient(sino3d, Angs, ang, r, x)` | `correct_detector_view(sino, ang_arr, ang, det_tilt, det_shift)` |
| `calib_precesion(sino3d, Angs, ang, phi, theta, center)` | `correct_precession_view(sino, ang_arr, ang, prec_phi, prec_theta, pt_c)` |
| `calib_proj_orient_view(shape, z, transX, rZ, centerZz, transD, rD)` | `misalignment_matrix(sino_shape, z, ax_shift, ax_tilt, ax_z, det_shift, det_tilt)` |
| `calib_proj_orient(sino3d, Views, transX, rZ, centerZz, phi, theta, centerAz, transD, rD, pitch)` | `correct_misalignment(sino, ang_arr, ax_shift, ax_tilt, ax_z, prec_phi, prec_theta, prec_z, det_shift, det_tilt, pitch)` |
| `hsino_calibrate(sino, Views, pitch, transX, rZ, cenZ_y, phi, theta, cenA_y, rD, RowsInt, crop)` | `helical_conjugate_pairs(sino, ang_arr, pitch, ax_shift, ax_tilt, ax_z, prec_phi, prec_theta, prec_z, det_tilt, v_int, crop)` |
| `h2psino_calibrate(sino, Views, pitch, transX, rZ, cenZ_y, phi, theta, cenA_y, rD, z)` | `helical_parallel_pairs(sino, ang_arr, pitch, ax_shift, ax_tilt, ax_z, det_tilt, z)` |
| `rmse(sino)` | `conjugate_rmse(pairs)` |
| `plot_calib_args(sino, nAngs, pitch, ...)` | `calib_grid_search(sino, na_rot, pitch, ..., v_int)`; the cost is `conjugate_mismatch(pairs)` |
| `min_params(params, sino)` | `conjugate_cost(params, sino, v_int)` |
| commented-out older `hsino_calibrate` | removed |

Parameter names: `transX` -> `ax_shift`, `rZ` -> `ax_tilt`, `centerZz` and
`cenZ_y` -> `ax_z`, `phi` -> `prec_phi`, `theta` -> `prec_theta`,
`centerAz` and `cenA_y` -> `prec_z`, `transD` -> `det_shift`, `rD` ->
`det_tilt`, `RowsInt` -> `v_int`, `Views` and `Angs` -> `ang_arr`,
`nAngs` -> `na_rot`.

### Behaviour changes

- Outputs keep the old layouts: `par_fp_misaligned` returns
  `(na, nz, nx)`, `helical_conjugate_pairs` `(na, n_int, nu, 2)`, the
  single-view corrections `(nv, nu)`, and centres are `(view, row, col)`
  as before.
- `correct_misalignment` returns a new array; `calib_proj_orient` wrote
  into its input.
- **`h2psino_calibrate` read one row too high** (it used
  `Z - nRows/2 - 0.5` where the rest of the module uses `nRows/2 - 0.5`).
  `helical_parallel_pairs(..., z=z + 1)` reproduces old results. Its
  unused arguments `phi`, `theta` and `cenA_y` are gone.
- `calib_grid_search` returns the cost with one axis per parameter and
  does not print or plot; `plot_calib_args` squeezed it, printed the best
  values and plotted for `cenA_y`. It resamples `v_int` (default row 0);
  `plot_calib_args` always used rows 15 to 64, so pass
  `v_int=np.arange(15, 65)` for the old numbers.
- `min_params` did not run (it passed `nAngs` where `Views` was
  expected); `conjugate_cost` builds the angles from `na_rot`.
- The forward model keeps its own view angle so calibrations made with it
  stay valid: its `ang` is the `vir.proj` angle `3*pi/2 - ang`.

---

## vir.trajectory -> vir.sino.helical

The helical functions take a `vir.acq.Scan` where they took a `Geom` (see
the `Geom` section); `v_arr` defaults to `vir.censpace(nv)`, the old row
positions.

| Old | New |
|---|---|
| `forward_project_phantom(phantom, Views, Rows, Cols, Z)` | `par_fp_helical(img, ang_arr, z_arr)` (unused `Rows`, `Cols` dropped) |
| `sino_axl2hel(sinoA, nRowsH, ViewsH, nAngsH, pitch, Z)` | `axial_to_helical(sino_axl, nv_hel, ang_arr, na_rot, pitch, z_arr)` |
| `sino_hel2axl(sinoH, geomH, AngsA, Z)` | `helical_to_axial(sino_hel, scan, ang_arr, z_int, v_arr)` |
| `sino_hel2axl180(sinoH, geomH, AngsA, Z)` | `helical_to_axial_conj(sino_hel, scan, ang_arr, z_int, v_arr)` |
| `sino_hel2hel(sinoAcq, geomAcq, geomInt, nRowsInt)` | `helical_to_helical(sino_hel, scan, scan_int, nv_int, v_arr)` |
| `sino_hel_subset(sino, geomH, nRows, z)` | `helical_subset(sino_hel, scan, z_int, v_arr)` -> `(sino_sub, scan_sub)` |

### Behaviour changes

- Inputs and outputs are `(na, nv, nu)`, as before;
  `helical_to_axial` and `helical_to_axial_conj` return
  `(na_axl, n_z, nu)`, one row per slice.
- `helical_subset` returns a cut copy of the scan and leaves `scan`
  alone; `sino_hel_subset` changed `geomH` in place.
- `axial_to_helical` treats the last angle interval like every other one
  (zeros outside the axial rows) and does not print; the old code
  printed "Extrapolation warning" there and extended edge rows instead.

---

## vir.psf and vir.blur -> vir.image.psf

`blur.py` held an exact copy of `LorentzianPSF` and is gone.

| Old | New | Arguments |
|---|---|---|
| `gaussianfunc1d`, `gaussianfunc2d`, `gaussianfunc2d_ortho` | `gaussian_1d`, `gaussian_2d`, `gaussian_2d_ortho` | `A` -> `a` |
| `gaussianfunc3d(xyz, ..., theta, phi, psi, A)` | `gaussian_3d(xyz, ..., ang_x, ang_y, ang_z, a)` | |
| `gaussianfunc3d_orth0` | `gaussian_3d_ortho` | |
| `gaussian1d(mu, sigma, A, nX)` | `gaussian_image_1d(n, mu, sigma, a)` | `n` first |
| `gaussian2d(mus, sigmas, theta, A, nX, nY)` | `gaussian_image_2d(shape, mu, sigma, theta, a)` | |
| `gaussian3d(mus, sigmas, angles, A, nX, nY, nZ)` | `gaussian_image_3d(shape, mu, sigma, angs, a)` | |
| `moments(imp)` | `impulse_moments(imp)` | |
| `fitGaussian2d(x, y, imp)`, `fitGaussian3d(x, y, z, imp)` | `fit_gaussian_2d(x_arr, y_arr, imp)`, `fit_gaussian_3d(...)` | `imp[ix, iy(, iz)]` |
| `LorentzianPSF(gamma, dPixel, dims, epsilon)` | `lorentzian_psf(gamma, d_pix, ndim, eps)` | |
| `estimatePSF(im_t, im_b, mask, kernel_size)` | `estimate_psf(img_sharp, img_blur, r_mask, kernel_shape)` | |
| `ls_ellipsoid(x, y, z)` | `fit_ellipsoid(x, y, z)` | |
| `polyToParams3D(vec, printMe)` | `ellipsoid_params(coef)` | |
| `processing/image_analysis.centroid(array, dPixel, center)` | `centroid(img, d_pix, center)` | |
| commented-out older Gaussian functions | removed | |

### Behaviour changes

- **Gaussian images are `img[ix, iy(, iz)]`.** `gaussian2d` returned
  `(nY, nX)` and `gaussian3d` `(nY, nX, nZ)` (meshgrid `xy` order):
  transpose old results, or swap the first two axes in 3-D.
- `fit_gaussian_2d` and `fit_gaussian_3d` take `imp[ix, iy(, iz)]`; the
  old fits took `imp[iy, ix]` and started x from the y grid. The starting
  widths are now scaled by the grid spacing.
- **`lorentzian_psf` is twice as wide.** `LorentzianPSF` stopped at half
  the distance where the function falls to `epsilon` (its edge was about
  4*epsilon); the kernel now reaches eps, so its normalised values are
  slightly lower. 2-D kernels are `(nx, ny)` (were `(nY, nX)`).
- `estimate_psf` crops about the PSF centre (index n//2); `estimatePSF`
  started the crop at `int(n/2 - k/2)`, one pixel low for an odd kernel
  in an even image. For odd image sizes the frequency mask is now centred
  on zero frequency (it was half a bin off).
- `centroid` raises `ValueError` for a wrong `d_pix` (it printed and
  returned 0) and works for 2-D and 3-D input and for `center=False`
  (the old function crashed there under NumPy 2).

---

## vir.fwhm and processing/image_analysis -> vir.image.resolution (and others)

| Old | New | Arguments |
|---|---|---|
| `fwhm_edge_profile(y, v)` | `fwhm_edge(prof, frac)` | |
| `fwhm_1d(profile, allow_multiple_max)` | `fwhm_1d(prof, allow_multiple_max, frac)` | |
| `fwhm_orth(img, allow_multiple_max)` | `fwhm_orth(img, allow_multiple_max)` | |
| `profile_img(img, p0, p1, dPix)` | `line_profiles(img, pt0, pt1, d_smp)` | |
| `imp_center(imp)` | `peak_center(imp)` (method `"local"`) | |
| `impulse_center(imp, method=0)`, `method=1` | `peak_center(imp, "max")`, `"com"` | |
| `impulse_profile(imp, samples, angles)` | `radial_profiles(imp, n_dir)` | always returns `(prof, angs)` |
| `fwhm_edge_profiles(ys, v)` with `norm_profile` | `fwhm_radii(imp, n_dir, frac)`, or `fwhm_edge(clean_profile(p))` per profile | |
| `norm_profile(profile, v)` | `clean_profile(prof, frac)` | |
| `impulse_characteristics(imp)` | `fwhm_surface_area(imp, n_dir=128)` | |
| `pad_image(img)`, `pad_vals` | `pad_to_peak(img)` | |
| `fwhm_ang(img, angles)` | `fwhm_rotated(img, angs)` | **radians** (were degrees) |
| `fwhm_pts(img, samples)` | `fwhm_contour_2d(img, n_ang)` | |
| `fit_error_ellipse(x, y)` | `fit_ellipse(x, y)` | |
| `ellipse_params2xy(params, samples)` | `ellipse_points(params, n)` | |
| `image_analysis.fwhm_xy(image, dPixel)` | `fwhm_orth(img)[::-1]` times `d_pix` | |
| `image_analysis.mtf3(image, dPixel, sigmas, nFreq, offset)` | `mtf_radial(img, d_pix, n_sigma, n_freq, offset)` | |
| `image_analysis.plot_mtf` | removed: `vt.plot_lines(freq, [mtf])` | |
| `image_analysis.interp_polar_values(image, radius, origin, nSamples, extent, theta0)` | `vir.image.polar.values_on_circle(img, r, pt_c, n, coverage, ang0)` | |
| `image_analysis.mask_circle` | `vir.image.masks.circle_mask` (see the core section) | |
| `image_analysis.polyfit2d(x, y, z, kx, ky, order)` | `vir.polyfit2d(x, y, z, kx, ky, order)` | `z[ix, iy]` |
| `image_analysis.center_image_max`, `roll_nd`, `fwhm_profile` | removed (they could not run); use `pad_to_peak` or `np.roll(a, shift, axis=tuple(range(a.ndim)))` | |

### Behaviour changes

- **Angles are radians** in `fwhm_rotated` and `fwhm_contour_2d`.
- `fwhm_edge` measures from the peak to the first crossing of the level,
  which is what `fwhm_edge_profile` did for monotonic profiles; for
  others the old interpolation was undefined. Its monotonic check never
  fired (it tested `all` instead of `any`).
- `fwhm_1d` raises "multimodal" whenever the maxima are not adjacent; the
  old check only fired when no two of them were.
- `peak_center` and `clean_profile` leave their input alone
  (`impulse_center(method=1)` and `norm_profile` overwrote it) and warn
  with `warnings` instead of printing.
- **`fit_ellipse` needs no scikit-image** and returns `a >= b` with
  `theta` in [0, pi). `EllipseModel` in scikit-image 0.26 fails on these
  inputs, so the old `fit_error_ellipse` no longer ran there.
- `mtf_radial` runs (`mtf3` used float indices and crashed) and does not
  print. Its background is the mean of the pixels outside the impulse
  region; `mtf3` divided their sum by all the pixels, which underestimated
  it.
- `polyfit2d` takes `z[ix, iy]` and stores the x^i y^j coefficient at
  `coef.reshape(kx + 1, ky + 1)[i, j]`, as `polygrid2d` expects; the old
  function took `z[iy, ix]`, stored it at `[j, i]` and failed for
  `kx != ky`.

### Simulated or real data, and the new real-data functions

`vir.image.resolution` is now grouped by the data it is for, and every
docstring starts with a "Use with:" line. Nothing was renamed.

- **Simulated, noiseless impulses:** `fwhm_edge`, `fwhm_1d`, `fwhm_orth`,
  `peak_center`, `radial_profiles`, `clean_profile`, `fwhm_radii`,
  `fwhm_surface_area`, `pad_to_peak`, `fwhm_rotated`, `fwhm_contour_2d`,
  `mtf_radial`, and `vir.image.psf.fit_gaussian_2d`, `fit_gaussian_3d`.
  They read widths off half-maximum crossings or fit with no background,
  so noise and a non-zero baseline bias them.
- **Real (noisy) data:** new, from the helical project's
  `compare_resolution.py` (now `moved_out/helical/plot_imp_resolution.py`,
  a short script on these, vt.resolution and vos):

| Script function | New | Notes |
|---|---|---|
| `find_feature(vol, smooth, border)` | `find_feature(img, smooth, border)` | `img[ix, iy(, iz)]`; returns `(ix, iy)` |
| `background_noise(vol, cy, cx, keep_out)` | `noise_std(img, exclude=box_mask(img.shape[:2], c, keep_out))` | `exclude` may be 2-D for a volume; new `vir.image.masks.box_mask` |
| `noise_region(vol, cy, cx, size)` | `noise_region(img, c, size, keep_out=15)` | stops `keep_out` short of the feature (see below); warns under 20 elements |
| `acf_halfwidth(vol, axis)` | `noise_acf_halfwidth(region, axis=None, detrend="line")` | every axis by default; `detrend="mean"` is less biased on short blocks |
| `max(1, (2 ax)^2 (2 az))` | `noise_cell_size(halfwidths)` | uses each axis's half width (the script reused x for y) |
| `fit_gauss3d(vol, cy, cx, dz, half)` | `fit_feature_gaussian(img, c, half, half_z, d_vox, model, cell)` | 2-D or 3-D; `model="xy_z"` (the script's) or `"ortho"`; errors times `sqrt(cell)`; positions from element 0 |
| window cut inside `fit_gauss3d` | `feature_window(img, c, half, half_z)` | returns the window and its start index |
| `blur_difference(a, b, key)` | `blur_difference(sigma_a, err_a, sigma_b, err_b)` | arrays work too |
| `analyse_volume(vol, name, dz, c, model)` | `analyse_feature(img, c, d_vox, half, keep_out, model)` | returns the fit dict without the name; `acf_halfwidth` per axis in `d_vox` units |
| `pairs(rows)` | `blur_pairs(fits, names)` | |
| `width_keys(row)` | `fit_width_keys(fit)` | |
| profile and model averaging inside `graph_x_profiles`, `graph_z_profiles` | `feature_profile(img, fit, axis, half, avg, d_vox)` | any axis; returns `(pos, prof, pos_model, model)`; the graphs are `vt.resolution.plot_profiles` |

- **Either:** `line_profiles`, `fit_ellipse`, `ellipse_points`,
  `filter_sobel`, `blur_difference`.

Differences from the script's calculations: `noise_region` could reach
across a small volume and include the feature (a 35-pixel block on a
60-pixel axis), which inflated the noise correlation and so the errors;
it now stops `keep_out` short. The noise cell uses the y half width too.
On the same data the fits were identical and the errors within a few
percent when the script was first moved. The current
`plot_imp_resolution.py` gives exactly the numbers and graphs of the
version it replaced (`verify/compare_imp_resolution.py`).

---

## processing/transformation and vir.dering -> vir.image.polar, vir.image.dering

scikit-image's `warp_polar` is replaced by `cart_to_polar`, which samples
the same points (checked against `warp_polar`) with angles measured from
axis 0 instead of the column axis.

| Old | New | Arguments |
|---|---|---|
| `transformation.MakeRadiusImage(nPixels, dPixel, center)` | `polar.polar_coords(shape, d_pix, pt_c)[0]` | `pt_c` in index units |
| `transformation.MakePhiImage(nPixels, dPixel, center)` | `polar.polar_coords(shape, d_pix, pt_c)[1]` | |
| `skimage.transform.warp_polar(img, output_shape=(n_ang, n_r))` | `polar.cart_to_polar(img, n_ang, n_r, r_max, pt_c, order)` | |
| `dering.polar_to_cart(polar_data, nX, nY, theta_step, range_step, order)` | `polar.polar_to_cart(img_pol, shape, r_max, pt_c, order)` | |
| `dering.polar_filter(img, kernel_max, axis, steps)` | `dering.polar_median_filter(img_pol, kernel_max, axis, n_ring)` | |
| `dering.dering(img, thresh_min, thresh_max, thresh_art_max, steps, thresh_art_min, azimuthal_kernel, radial_kernel, return_art)` | `dering.dering(img, thresh_min, thresh_max, art_min, art_max, kernel_az, kernel_r, n_ring, n_ang, return_art)` | |

### Behaviour changes

- `polar_coords` returns `[ix, iy]` arrays (the old ones were `[iy, ix]`),
  uses each axis's own size and spacing (the old y axis used the x edge)
  and moves the origin to `pt_c` (the old `center` shrank the grid
  instead of shifting it).
- **`dering` removes rings better.** The old forward and inverse polar
  maps had centres half a pixel apart and slightly different radial
  scales, the 0/360 degree seam copied the last row instead of the first,
  and non-square images crashed. On a test slice with three rings the
  mean error fell from 2.0 (old) to 1.2 (input 2.4).

---

## vir.phantoms

The voxelised shapes from `vir.proj.analytic_sino` live here, and
phantoms take their sphere tables as arrays. The Derenzo phantom (its
table and the function that builds the sphere pattern from it) moved out
to the project that uses it.

| Old | New |
|---|---|
| `Phantom(spheres)`: `S`, `nS`, `updateSpheres`, `formatSpheres`, `sphereExtent`, `minDetectorElems(dDets, pow2)` | `Phantom(spheres)`: `spheres`, `n_s`, `update`, `format_spheres` (module function), `extent`, `min_detector(d_det, pow2)`, new `voxelize` |
| `DiscretePhantom(nPixels, dPixel)`, `updatePhantomDiscrete(spheres)` | `voxelize_spheres(spheres, shape, d_pix)` (partial volume), or `vir.image.masks.sphere_mask` per sphere for 0/1 masks |
| `DerenzoPhantomSpheres(value, z, scale)` | moved out: `moved_out/derenzo/derenzo.py`, `derenzo_spheres(table, z_span, scale, rho)` with `table = np.loadtxt("derenzo3d.csv", delimiter=",")` |
| `discrete_sphere(nPixels, center, radius)` | `vir.image.masks.sphere_mask(shape, radius, c)` with `c = np.array(shape)/2 - 0.5 + center` |
| `discrete_circle(nPixels, center, radius)` | `vir.image.masks.circle_mask(shape, radius, c)`, same `c` |
| `discrete_circle(..., upsample=k)` | `voxelize_circle((x0, y0, r), shape)` (exact area fractions) |
| `vir.proj.analytic_sino.voxelize_circle`, `voxelize_sphere` | `vir.phantoms.voxelize_circle`, `voxelize_sphere` |

### Behaviour changes

- `min_detector` computes `ceil(dz/dv)`; `minDetectorElems` had
  `ceil(dz)/dv`.
- Voxelised phantoms hold partial-volume fractions; `DiscretePhantom`
  held 0/1 masks. The masks count a voxel whose centre is exactly on the
  surface as inside (the old test was strict).

### New shapes

- `voxelize_polyhedron(P, shape, d_pix, rho, n_quad)`: exact voxel
  fractions of a convex polyhedron given as planes `[n, d]`, inside
  `n.x <= d`.
- `voxelize_mesh(tri, shape, d_pix, rho, n_sub)` and `mesh_volume(tri)`:
  closed triangle meshes, `(n_tri, 3, 3)`; exact in z, `n_sub` x `n_sub`
  sample lines per voxel in x and y. vir reads no files: load an STL file
  with `vos.read_stl(path)` and pass the triangles.

---

## New functions moved from tomo-tools

Not changes to old vir code: general functions that tomo-tools kept its
own copies of now live in vir, and tomo-tools imports them. Each gives
the same numbers as the tomo-tools original
(`verify/compare_tomo_tools.py`).

| tomo-tools | vir |
|---|---|
| `recon.sharpness` | `vir.image.quality.sharpness` |
| `consistency.slice_metrics` | `vir.image.quality.negativity`, `histogram_entropy`, `sharpness` |
| `stripe_removal.ring_level` | `vir.image.quality.ring_level` |
| `recon.opposed_center(sino, mode)` | `vir.sino.rotation.opposed_center(sino, ang_arr)` -> `(center, ncc, n_pairs)`; pairs found from the angles |
| `stripe_removal.noise_sigma`, `stripe_profile`; `diagnostics.stripe_level` | `vir.sino.stripes.noise_sigma`, `stripe_profile`, `stripe_level` (also `(na, nv, nu)`) |
| `diagnostics.mad` | `vir.robust_std` |
| `flatfield._bp`, `_phase_shift` | `vir.image.registration.bandpass`, `phase_correlation` |
| `flatfield.defect_mask`, `repair` | `vir.image.masks.outlier_mask`, `fill_masked` |
| `calibration._patch_shift`, `refined_shift`, `_masked_ncc_fft` | `vir.image.registration.patch_shift`, `refined_shift`, `masked_ncc` |
| `consistency.profile_shift` | `vir.image.registration.profile_shift` |
| `consistency.fit_vee` | `vir.fit_vee` |
| `calibration.peak_from_scan(ms, ncc)` | `vir.parabola_vertex(ms, 1 - ncc)` |
| `survey._robust_fit` | `vir.huber_lstsq` |

Shifts follow one rule everywhere: `s` means `b(x) ~ a(x - s)`, as
`scipy.ndimage.shift(a, s)`, per array axis.

---

## Square geometry -> line geometry, and the EGP project

The square (four-sided translational) geometry served one project, the
EGP pyramid muon imager, so it moved there (`egp.libraries.square_geom`).
vir keeps the general piece: one bank of sources facing one parallel
detector bank, the **line geometry**. A source sits at `(DSO, p, z)`;
detector bin `(u, v)` sits at `(DSO - DSD, p + u, z + v)`. Sources are
given as arrays, so irregular spacing and gaps need no extra options, and
each source may be a run of width `wsrc_p` x `wsrc_z` split into
`nsrc_lets` sourcelets, with a mask of which sourcelets each detector
bin may use. Sinograms are `(nsrc_p, nsrc_z, nv, nu)`; the volume is
centred on the origin and must lie in front of the sources
(`nx*d_pix/2 < DSO`).

| Old | New |
|---|---|
| `rd_fp_square(img, nu, nv, nsrc_p, nsrc_z, DSO, DSD, du, dv, dsrc_p, dsrc_z, su, sv, ssrc_p, ssrc_z, d_pix, joseph)` | `rd_fp_line(img, nu, nv, src_p_arr, src_z_arr, DSO, DSD, du, dv, su, sv, d_pix, joseph)` with `src_p_arr = pf.censpace(nsrc_p, dsrc_p, ssrc_p)`, likewise z |
| `rd_bp_square`, `dd_bp_square` | `rd_bp_line`, `dd_bp_line` |
| `dd_fp_square(...)` | `dd_fp_line(..., wsrc_p=0, wsrc_z=0, nsrc_lets=1, src_lets_mask_p=None, src_lets_mask_z=None)` |
| `sphere_sino_square`, `polyhedron_sino_square` | `sphere_sino_line`, `polyhedron_sino_line` (same source options; `polyhedron_sino_line` has a numba kernel) |
| `vir.acq.ray_ends_square` | EGP `square_geom.ray_ends_square` |
| `scripts/sirt_square.py` | EGP `scripts/sirt_square.py` |

Side k of the old square sinogram (its first axis, or the last for the
old `dd`) is

```python
np.rot90(img, -k, axes=(0, 1))          # rotate the volume, not the data
dd.dd_fp_line(np.rot90(img, -k, axes=(0, 1)), nu, nv, src_p_arr,
              src_z_arr, DSO, DSD, du, dv, su, sv, d_pix)
```

and the back projection of side k is `np.rot90(dd_bp_line(...), k,
axes=(0, 1))`. The four sides together match the old functions to float32
rounding (rd, dd and both analytic sinograms checked).

New in the same change:

| Function | What it does |
|---|---|
| `vir.proj.dd.src_lets_runs` | turns sourcelet masks into runs of valid sourcelets, the form the line projector integrates exactly |
| `vir.analytic_geom.line_polyhedron_inter(L, P)` | entry and exit parameters of lines through a convex polyhedron |
| `vir.phantoms.voxelize_polyhedron(P, shape, d_pix, rho, n_quad)` | exact partial-volume voxelisation of a convex polyhedron (break points at vertex heights and edge crossings) |
| `vir.recon.wls.wls` | weighted least squares (separable-surrogate step) for any projector pair, with a mask, bounds and a proximal step |
| `vir.recon.wls.poisson_linearize(n, n0, dn0)` | Poisson counts -> linearised residual and inverse-variance weight |
| `vir.phantoms.mesh_volume`, `voxelize_mesh(tri, shape, d_pix, rho, n_sub)` (read the mesh with `vos.read_stl`) | Triangle meshes (ASCII or binary STL) and their partial-volume voxelisation (exact in z, n_sub x n_sub samples in x, y; holes and overlapping bodies handled by the winding number) |
| `vir.recon.tv.tv_norm`, `tv_prox` | total variation and its proximal step (masked Chambolle) |
| `vir.recon.tv.make_prox(lam, mask, n_iter)` | the TV step for the `prox` argument of `sirt` and `wls`, warm-started from its previous call: `prox=tv.make_prox(lam)` |

`sirt` and `wls` share their callback rule: `callback(k, img)`, or
`callback(k, img, misfit)` when the callback takes three arguments (the
misfit is only computed then). They also share the order of the
constraints after each step: prox, then bounds, then mask (the private
`vir.recon._shared`). The ray-driven line kernel now loops with u
innermost, like the other kernels; results change only by float32
rounding.

---

## Archived, moved out and deleted files

Every file of the old vir now has one of the homes below or one in the
sections above; `verify/compare_step8.py` checks the full list.

**Archived in `vir/deprecated/`** (kept for reference; not imported by
`vir`, not maintained or tested; each file's header says what it needs):

| Old | New |
|---|---|
| `deprecated/proj.py`, `proj_ctype.py`, `proj_cuda.py`, `proj_mp.py`, `proj_numba.py`, `projection_c.c` | same names in `vir/deprecated/` |
| `mpct.py`, `proj1.py`, `processing/proj2.py` | `vir/deprecated/mpct.py`, `proj1.py`, `proj2.py` |
| `iter/siddons.c`, `iter/siddons.h` | `vir/deprecated/siddons.c`, `siddons.h` |

Changes to the archived code: `vir.mpct` imports now read
`vir.deprecated.mpct`; `proj_ctype` and `proj_mp` find `projection.so` or
`projection.dll` next to themselves with `pathlib`, so the path works on
any OS; `vir.deprecated/__init__.py` no longer tries to import its modules
or prints when one is missing (import the one you want explicitly).

**Scripts** (outside the package, in `scripts/`):

| Old | New |
|---|---|
| `processing/Example_Scripts/spectrums_examples.py` | `scripts/examples/xcompy_spectrum.py`, ported to `xcompy.Spectrum` (Boone120kV; the Accuray spectra moved out); now plots beam hardening and checks its numbers |
| `tv.py`, `processing/sphere_test.py`, `processing/rot_img.py` | `moved_out/archive/`, as they were: they need removed modules or scikit-image |
| second half of `images.py` (wobble phantom views) | `moved_out/archive/wobble_views.py`, as it was (machine-specific paths, undefined arrays) |

**Moved out of the library:**

| Old | New |
|---|---|
| `processing/SIRT/sirt.py`, `sirt_test_lets.py` | `moved_out/pyramid/` (depend on `pyrm_funcs`) |
| `processing/plot_helical_sampling.py` | `moved_out/helical/plot_helical_sampling.py`, ported to the new vir (`vir.acq.Scan`, `vir.censpace`, `vt.multiple_formatter`); writes `P1_p8.pdf`, `P2_p8.pdf`, `P3_p8.pdf` to the folder you give it |
| `dering/0031-9155_54_12_018.pdf` | `docs/` (the reference for `vir.image.dering`) |

**Deleted:**

| Old | Why |
|---|---|
| `blur.py` | exact copy of `psf.LorentzianPSF` (now `vir.image.psf.lorentzian_psf`) |
| `deprecated/projection_c (vargasp@uchicago.edu).c` | sync-conflict copy of `projection_c.c` |
| `processing/P1_p8.pdf`, `P2_p8.pdf`, `P3_p8.pdf` | output of `plot_helical_sampling.py`; rerun the script to remake them |
| `processing/filt2.py` | broken copy of scikit-image's radon module; `vir.recon` replaces it |
| `processing/geom.py` | `plane3pts_std`, `line2pts_parm`, `line_plane_int` are `vir.analytic_geom.plane_from_points`, `line_from_points`, `line_plane_inter` (same intersection points to 1e-13) |
| `processing/vir_vert.py` | scratch with a syntax error |

