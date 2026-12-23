"""
Derenzo phantom: sphere tables for a 3-D Derenzo pattern, from a table of
one repeat of its two hexagonally close-packed layers (derenzo3d.csv).

Moved out of vir.phantoms in the 2026 reset: it belongs with the project
that uses the Derenzo table. It returns a sphere table [x, y, z, r,
value] for vir.phantoms.voxelize_spheres or vir.phantoms.Phantom.

    table = np.loadtxt("derenzo3d.csv", delimiter=",")
    spheres = derenzo_spheres(table, z_span=10.0)
    img = vir.phantoms.voxelize_spheres(spheres, shape, d_pix)
"""

import numpy as np

from vir import censpace


def derenzo_spheres(table, z_span=10.0, scale=1.0, rho=1.0):
    """
    Return the spheres of a 3-D Derenzo phantom: the two layers of the
    table repeated along z, hexagonally close packed, over z_span.

    Parameters
    ----------
    table : (n, 4) array_like
        [x, y, z, r] of one repeat: rows with z = 0 are the first layer,
        the rest the offset layer. Each radius set's layer spacing is
        twice its offset z.
    z_span : float, optional
        z range to fill; every layer whose centre fits is kept. Default 10.
    scale : float, optional
        Multiplies positions and radii. Default is 1.
    rho : float, optional
        Sphere value. Default is 1.

    Returns
    -------
    spheres : (n_s, 5) ndarray
        [x, y, z, r, value].
    """
    table = np.asarray(table, dtype=float)
    layer0 = table[table[:, 2] == 0]
    layer1 = table[table[:, 2] != 0]
    radii, n0 = np.unique(layer0[:, 3], return_counts=True)
    _, n1 = np.unique(layer1[:, 3], return_counts=True)
    dz = 2.0*np.unique(table[:, 2])[1:]          # layer spacing per radius

    nz0 = (2*((z_span/2)//dz) + 1).astype(int)
    nz1 = (2*(((z_span/2 - dz/2)//dz) + 1)).astype(int)

    out = []
    for i, r in enumerate(radii):
        s0 = np.tile(layer0[layer0[:, 3] == r], (nz0[i], 1))
        s1 = np.tile(layer1[layer1[:, 3] == r], (nz1[i], 1))
        s0[:, 2] = np.repeat(censpace(nz0[i], dz[i]), n0[i])
        s1[:, 2] = np.repeat(censpace(nz1[i], dz[i]), n1[i])
        out.append(np.vstack([s0, s1]))
    spheres = np.vstack(out)*scale
    return np.hstack((spheres, np.full((spheres.shape[0], 1), rho)))
