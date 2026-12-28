"""Compare the step-2 rewrite with the original modules (not shipped)."""
import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np

ORIG = Path(sys.argv[1])
sys.path.insert(0, str(Path(sys.argv[2])))   # new src/


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


oc = load("o_core", ORIG / "core/core_funcs.py")
og = load("o_geom", ORIG / "analytic_geom.py")
oa = load("o_aff", ORIG / "affine_transforms.py")
orays = load("o_rays", ORIG / "proj_geom.py")
fixed = load("fixed_core", Path(sys.argv[3]))   # core_funcs cleaned 12-20

import vir
from vir.acq import Detector, Grid, Scan
from vir.acq import ray_ends_circular, ray_ends_square
from vir import affine as na
from vir import analytic_geom as ng
from vir import coords as ncoord
from vir.image.masks import circle_mask, mask_outside_circle

rng = np.random.default_rng(0)
res = {}


def ok(a, b, **kw):
    if isinstance(a, tuple) or isinstance(b, tuple):
        return all(ok(x, y, **kw) for x, y in zip(a, b))
    return np.allclose(np.asarray(a, float), np.asarray(b, float),
                       equal_nan=True, **kw)


# ---- core
res["as_vector"] = ok(vir.as_vector(3, 4), oc.np_array(3, 4)) and \
    ok(vir.as_vector([1, 2, 3], 3), oc.np_array([1, 2, 3], 3))
a = rng.normal(size=(8, 12, 6))
res["rebin"] = ok(vir.rebin(a, (4, 3, 2)), oc.rebin(a, (4, 3, 2)))
res["censpace"] = ok(vir.censpace(7, .3, 2.), oc.censpace(7, .3, 2.))
res["boundspace"] = ok(vir.boundspace(7, .3, 2.), oc.boundspace(7, .3, 2.))
res["sample_circle"] = ok(vir.sample_circle(2., 16), oc.sample_circle(2., 16))
res["sample_sphere"] = ok(vir.sample_sphere(2., 50), oc.sample_sphere(2., 50))
x, y, z = rng.normal(size=(3, 20))
res["cart_to_pol"] = ok(ncoord.cart_to_pol(x, y), oc.cart2circ(x, y))
res["pol_to_cart"] = ok(ncoord.pol_to_cart(*oc.cart2circ(x, y)), (x, y))
res["cart_to_sph"] = ok(ncoord.cart_to_sph(x, y, z), oc.cart2sph(x, y, z))
res["sph_to_cart"] = ok(ncoord.sph_to_cart(*oc.cart2sph(x, y, z)), (x, y, z))

# ---- analytic_geom
Pts = rng.normal(size=(5, 2, 3))
res["point_point_dist"] = ok(ng.point_point_dist(Pts[:, 0], Pts[:, 1]),
                             og.pts_dist(Pts))
L = rng.normal(size=(5, 2, 3))
p = rng.normal(size=3)
res["line_point_dist"] = ok(ng.line_point_dist(L, p), og.line_pt_dist(L, p))
res["line_from_points"] = ok(ng.line_from_points(p, Pts[:, 0]),
                             og.parametric_line(p, Pts[:, 0]))
a3, b3, c3 = rng.normal(size=(3, 4, 3))
res["plane_from_points"] = ok(
    ng.plane_from_points(a3, b3, c3),
    [ng.plane_normalize(og.plane_params(a3[i], b3[i], c3[i]))
     for i in range(4)])
Pg = rng.normal(size=(6, 4))
P = ng.plane_normalize(Pg)
res["line_plane_inter"] = ok(ng.line_plane_inter(L, Pg[0]),
                             og.plane_line_inter(L, Pg[0]))
S = np.r_[rng.normal(size=3), 2.0]
res["line_sphere_inter"] = ok(ng.line_sphere_inter(L, S),
                              og.sphere_line_inter(L, S))
res["plane_sphere_inter"] = ok(ng.plane_sphere_inter(P, S),
                               og.sphere_plane_inter(Pg, S))
r_o, d_o = og.sphere_plane_inter_dist(Pg[0], S)
res["plane_sphere_dist"] = ok(abs(ng.plane_sphere_dist(P[0], S)), d_o)
res["plane_sphere_inter_radius"] = ok(
    ng.plane_sphere_inter_radius(P[0], S), np.nan_to_num(r_o))
V = np.array([[0, 0, 2], [1, 0, 2], [1.2, 1, 2], [0, 1.1, 2.]])
apex = np.array([0.3, 0.4, 0.])
A, Ae, O1, O2 = og.sa_ba_pym(apex, *V, f=0.5)
res["polygon_area"] = ok(ng.polygon_area(V), A)
res["polygon_solid_angle"] = ok(ng.polygon_solid_angle(V, apex), O1)
res["pyramid_solid_angle"] = ok(ng.pyramid_solid_angle(apex, V), O1) and \
    ok(ng.pyramid_solid_angle(apex, V, 0.5), O2)
res["pyramid_effective_area"] = ok(ng.pyramid_effective_area(apex, V), Ae)
res["pyramid_apex_angles"] = ok(ng.pyramid_apex_angles(apex, V),
                                og.da_pyramid(apex, *V))
res["polygon_solid_angle(xyz)"] = ok(ng.polygon_solid_angle(V),
                                     og.pyramid_sa(*V.T))
res["rect_pyramid_solid_angle"] = ok(ng.rect_pyramid_solid_angle(.4, .7),
                                     og.sa_pyramid(.4, .7))
res["cone_solid_angle"] = ok(ng.cone_solid_angle(.4), og.sa_cone(.4))
x1, y1 = rng.normal(size=(2, 50))
res["rect_solid_angle"] = ok(ng.rect_solid_angle(x1, x1 + 1, y1, y1 + 2, 3.),
                             og.rect_solid_angle(x1, x1 + 1, y1, y1 + 2, 3.))
res["rect_projected_solid_angle"] = ok(
    ng.rect_projected_solid_angle(x1, x1 + 1, y1, y1 + 2, 3.),
    og.rect_projected_solid_angle(x1, x1 + 1, y1, y1 + 2, 3.))
u = np.arange(16.)
ua, ub = np.meshgrid(u, u, indexing="ij")
res["rect_rect_etendue"] = ok(
    ng.rect_rect_etendue(ua, ua + 1, 0, 1, ub, ub + 1, 0, 1, 40.),
    og.parallel_rect_etendue(ua, ua + 1, 0, 1, ub, ub + 1, 0, 1, 40.))
res["points_from_grid"] = ok(ng.points_from_grid([1, 2], [3, 4, 5], 6),
                             og.broadcast_pts([1, 2], [3, 4, 5], 6))

# ---- affine
A23 = rng.normal(size=(2, 3))
res["affine_to_rank"] = ok(na.affine_to_rank(A23, 4), oa.rankIdn(A23, 4)) \
    and ok(na.affine_to_rank(A23, 2), oa.rankIdn(A23, 2))
res["translation_matrix"] = ok(na.translation_matrix((1, 2, 3)),
                               oa.transMat((1, 2, 3)))
for args, kw in [((0.3,), {}), ((0.3,), {"center": (5, 6)}),
                 (((.1, .2, .3),), {}), (((0, 0, .3),), {"center": (5, 6, 7)}),
                 (((.1, .2),), {"seq": "XYZ", "extrinsic": False})]:
    kw_new = {("pt_c" if k == "center" else k): v for k, v in kw.items()}
    if "extrinsic" in kw_new:      # the old flag was inverted (MIGRATION)
        kw_new["extrinsic"] = not kw_new["extrinsic"]
    res[f"rotation_matrix{args}{kw}"] = ok(na.rotation_matrix(*args, **kw_new),
                                           oa.rotateMat(*args, **kw))
res["scale_matrix"] = ok(na.scale_matrix((2, .5), pt_c=(3, 4)),
                         oa.scaleMat((2, .5), center=(3, 4))) and \
    ok(na.scale_matrix((2, .5, 3)), oa.scaleMat((2, .5, 3)))
for shp in [(5, 6), (4, 5, 6)]:
    for hom in (False, True):
        res[f"index_coords{shp}{hom}"] = ok(na.index_coords(shp, hom),
                                            oa.coords_array(shp, ones=hom))
img = rng.random((12, 13, 14)).astype(np.float32)
c = np.array(img.shape)/2 - .5
R_o = oa.rotateMat((0, 0, -.4), center=c) @ oa.transMat((0, 0, -1.5))
R_n = na.rotation_matrix((0, 0, -.4), pt_c=c) @ na.translation_matrix(
    (0, 0, -1.5))
res["resample (rotate a volume)"] = ok(
    na.resample(img, np.round(R_n @ na.index_coords(img.shape, True), 6)),
    oa.coords_transform(img, np.round(R_o @ oa.coords_array(img.shape, True),
                                      6)))

# ---- acq: Grid, Detector
g_o = oc.Grid3d([4, 5, 6], [1, .5, 2], [0, 1, 2])
g_n = Grid((4, 5, 6), (1, .5, 2), (0, 1, 2))
res["Grid"] = all(ok(getattr(g_n, f"{a}_arr"), getattr(g_o, a.upper()))
                  and ok(getattr(g_n, f"{a}_bnd_arr"),
                         getattr(g_o, a.upper() + "b")) for a in "xyz") \
    and (g_n.nx, g_n.dy, g_n.z_c) == (g_o.nX, g_o.dY, g_o.oZ)
d1_o = oc.Detector1d(16, 1.2, 500, .25, 3)
d1_n = Detector(nu=16, du=1.2, su=.25, nu_lets=3)
res["Detector (1-D)"] = ok(d1_n.u_arr, d1_o.Dets) and \
    ok(d1_n.u_lets_arr, d1_o.Det2_lets) and d1_n.du_let == d1_o.dDet_let
d2_o = oc.Detector2d([16, 4], [1.2, 1.], 500, [.25, .1], [3, 2])
d2_n = Detector(nu=16, du=1.2, su=.25, nv=4, dv=1., sv=.1, nu_lets=3,
                nv_lets=2)
res["Detector (2-D)"] = ok(d2_n.u_arr, d2_o.W) and ok(d2_n.v_arr, d2_o.H) \
    and ok(d2_n.u_lets_arr, d2_o.W2_lets) and ok(d2_n.v_lets_arr, d2_o.H2_lets)

# ---- acq: Scan vs Geom (zTran rows/rotation == pitch*collimation, nv rows)
nv_rows, z_tran = 16, 8.0
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    geo = oc.Geom(nViews=96, coverage=3*2*np.pi, zTran=z_tran)
scn = Scan(na=96, coverage=3*2*np.pi, pitch=z_tran/nv_rows,
           collimation=nv_rows)
res["Scan angles/z"] = ok(scn.ang_arr, geo.Views) and \
    ok(scn.z_arr, geo.Z) and scn.na_rot == geo.nAngles and \
    np.isclose(scn.dz, geo.dZ)
v_rows = vir.censpace(nv_rows)
for av in (False, True):
    for ang in (0.0, 0.3, 2*np.pi/32*5, 5.9):
        new = scn.interp_z([-3.2, 0., 1.7, 5.5], ang, v_rows, all_views=av)
        old = geo.interpZ([-3.2, 0., 1.7, 5.5], ang, nv_rows, all_views=av)
        res[f"interp_z all_views={av} ang={ang:.2f}"] = all(
            ok(a_, b_) for a_, b_ in zip(new, old))
gf_o = oc.Geom(nViews=360, fan_angle=.5, src_iso=500, src_det=1000)
gf_n = Scan(na=360, fan_angle=.5, DSO=500, DSD=1000)
res["Scan fan"] = gf_n.fov == gf_o.fov and ok(gf_n.u_arr(10), gf_o.bins(10)) \
    and ok(gf_n.gamma_arr(10), gf_o.gammas(10)) and gf_n.kind == "fan"
V100 = np.linspace(0, 4*np.pi, 100, endpoint=False)
f_o = fixed.Geom(nViews=96, coverage=6*np.pi, zTran=8.0)
f_o.updateViews(V100)
s2 = Scan(na=96, coverage=6*np.pi, pitch=.5, collimation=16)
s2.update_angles(V100)
res["update_angles == fixed updateViews"] = ok(s2.z_arr, f_o.Z) and \
    s2.na_rot == f_o.nAngles

# ---- rays
uu = np.linspace(-5, 5, 11)
angs = np.linspace(0, np.pi, 7)
so, to = orays.geom_circular(uu, angs, "par")
sn, tn = ray_ends_circular(uu, angs, "par")
res["ray_ends_circular par (unchanged)"] = ok(sn, so) and ok(tn, to)
vv = np.linspace(-2, 2, 5)
so, to = orays.geom_circular(uu, angs, "par", DetsZ=vv)
sn, tn = ray_ends_circular(uu, angs, "par", v_arr=vv)
# new rays are (na, nv, nu, 3), the old ones (na, nu, nv, 3)
res["ray_ends_circular par + v (axes 1, 2 swapped)"] = ok(
    np.swapaxes(sn, 1, 2), so) and ok(np.swapaxes(tn, 1, 2), to)
for kind, v in (("fan", None), ("fan", vv), ("cone", vv)):
    so, to = orays.geom_circular(uu, angs + np.pi, kind, src_iso=50.,
                                 det_iso=30., DetsZ=v)
    sn, tn = ray_ends_circular(-uu, angs, kind, DSO=50., DSD=80., v_arr=v)
    if v is not None:
        sn, tn = np.swapaxes(sn, 1, 2), np.swapaxes(tn, 1, 2)
    res[f"ray_ends_circular {kind}{'' if v is None else '+v'}: "
        "new(ang, u) == old(ang+pi, -u)"] = ok(sn, so, atol=1e-9) and \
        ok(tn, to, atol=1e-9)
s_c, t_c = ray_ends_circular(uu, angs, "fan", DSO=50., DSD=80.)
res["fan source at DSO*(cos, sin) (vir.proj gantry)"] = ok(
    s_c[:, 0, :2], 50*np.c_[np.cos(angs), np.sin(angs)])
so, to = orays.geom_square(uu, 7., angs)
sn, tn = ray_ends_square(uu, 7., angs)
res["ray_ends_square"] = ok(sn, so) and ok(tn, to)

# ---- masks (original was off-centre; compare with the fixed version)
im = rng.random((10, 9))
res["mask_outside_circle == fixed mask"] = ok(
    mask_outside_circle(im, fill=-1), fixed.mask(im, fill=-1))
m = circle_mask((10, 10))
res["circle_mask symmetric"] = np.array_equal(m, m[::-1]) and \
    np.array_equal(m, m.T)

bad = [k for k, v in res.items() if not v]
print(f"{len(res)} checks, {len(bad)} failed")
for k in bad:
    print("  FAIL", k)
