"""
SIRT reconstruction of a cube in the translational square geometry with
the distance-driven projectors. Replaces the test blocks at the end of
the old iter/sirt_dd.py and iter/sirt_numba.py.

Run from a shell: python sirt_square.py. Needs numba for useful speed.
To use your own phantom, load it with vt or numpy here and pass it as img.
"""

import time

import numpy as np

from vir.proj import dd
from vir.recon import sirt


def main():
    # Phantom
    nx, ny, nz = 64, 64, 64
    d_pix = 1.0
    img = np.zeros((nx, ny, nz), dtype=np.float32)
    img[24:40, 24:40, 24:40] = 1.0

    # Geometry
    geom = dict(nu=129, nv=64, nsrc_p=96, nsrc_z=10, DSO=40.0, DSD=72.0)
    det = dict(du=1.0, dv=1.0, su=0.0, sv=32.0, dsrc_p=0.5, dsrc_z=0.5,
               ssrc_p=0.0, ssrc_z=-27.0, d_pix=d_pix)

    def fp(x):
        return dd.dd_fp_square(x, **geom, **det)

    def bp(s):
        return dd.dd_bp_square(s, img.shape, geom["DSO"], geom["DSD"],
                               norm=False, **det)

    sino = fp(img)

    def report(k, x):
        print(f"SIRT iteration {k}: max {x.max():.3f}")

    start = time.perf_counter()
    rec = sirt.sirt(sino, fp, bp, img.shape, n_iter=50, lam=1.0,
                    callback=report)
    print(f"{time.perf_counter() - start:.1f} s, "
          f"mean error {np.abs(rec - img).mean():.4f}")


if __name__ == "__main__":
    main()
