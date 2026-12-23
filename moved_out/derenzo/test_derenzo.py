"""Test for derenzo.py (run with pytest from this folder)."""

import numpy as np

from derenzo import derenzo_spheres


def test_derenzo_spheres_layers():
    table = np.array([[0.0, 0.0, 0.0, 1.0], [2.0, 0.0, 0.0, 1.0],
                      [1.0, 1.7, 1.0, 1.0]])           # spacing 2 in z
    s = derenzo_spheres(table, z_span=6.0, scale=2.0, rho=5.0)
    assert s.shape[1] == 5 and np.all(s[:, 4] == 5.0)
    first = s[np.isin(s[:, 0], (0.0, 4.0))]
    offset = s[s[:, 0] == 2.0]
    assert np.allclose(np.unique(first[:, 2]), 2.0*np.array([-2, 0, 2]))
    # layers whose centres reach z_span/2 are kept, as before
    assert np.allclose(np.unique(offset[:, 2]), 2.0*np.array([-3, -1, 1, 3]))
    assert np.all(s[:, 3] == 2.0)
