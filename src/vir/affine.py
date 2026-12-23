"""
Affine transformation matrices (translation, rotation, scaling) and
resampling of an array at transformed index coordinates.

Typical use, rotating a volume about its centre:

    coords = index_coords(img.shape, homogeneous=True)
    R = rotation_matrix((0, 0, ang), pt_c=np.array(img.shape)/2 - 0.5)
    img_rot = resample(img, R @ coords)

Variables
---------
Stems and affixes follow the package variable library. Symbols used only
here:

    A           (n, m)              affine matrix
    rank        int                 size of a square affine matrix
    t_vec       (k,)                translation vector [index units]
    pt_c        (k,)                centre of rotation or scaling
    seq         str                 Euler axis sequence, e.g. 'XYZ'
    coords      (..., rank, n_last) index coordinates (layout below)

Conventions
-----------
Matrices act on column vectors in homogeneous coordinates: for k spatial
dimensions a full affine matrix has rank k + 1, with the translation in
the last column. A rank-3 matrix is either a 2-D affine matrix or a 3-D
rotation without translation; rotation_matrix picks the rank from its
arguments.

index_coords returns coordinates with the coordinate axis second to last,
shape (n0, ..., n_{k-2}, rank, n_{k-1}), so that A @ coords applies A to
every voxel with one matrix product and no transposes. Matrices and
coordinates are float32 to keep full-volume coordinate arrays small.
"""

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation


def affine_to_rank(A, rank):
    """
    Return an affine matrix padded with the identity, or cropped, to size
    rank x rank.

    Parameters
    ----------
    A : (n, m) array_like
        Affine matrix.
    rank : int
        Size of the result.

    Returns
    -------
    A_r : (rank, rank) ndarray
        A in the top-left corner of a rank x rank identity when rank exceeds
        either size of A, otherwise A[:rank, :rank].

    Notes
    -----
    Padding keeps the rotation or scaling block but does not move a
    translation column to the new last column.
    """
    A = np.asarray(A)
    n, m = A.shape
    if rank > n or rank > m:
        A_r = np.identity(rank, dtype=np.float32)
        n, m = min(n, rank), min(m, rank)
        A_r[:n, :m] = A[:n, :m]
        return A_r
    return A[:rank, :rank]


def translation_matrix(t_vec, rank=None):
    """
    Return an affine translation matrix.

    Parameters
    ----------
    t_vec : float or (k,) array_like
        Translation [index units].
    rank : int, optional
        Size of the matrix. Default is k + 1.

    Returns
    -------
    T : (rank, rank) float32 ndarray
        Identity with t_vec in the first k rows of the last column, e.g. for
        k = 2:  [[1, 0, tx], [0, 1, ty], [0, 0, 1]].
    """
    t_vec = np.asarray(t_vec)
    k = t_vec.size
    if rank is None:
        rank = k + 1
    T = np.identity(rank, dtype=np.float32)
    T[:k, -1] = t_vec
    return T


def rotation_matrix(ang, pt_c=None, seq='XYZ', extrinsic=True, rank=2):
    """
    Return an affine rotation matrix, optionally about a centre.

    Parameters
    ----------
    ang : float or (k,) array_like
        Rotation angles [rad]. One angle rotates about the last axis in seq;
        k angles use the last k axes of seq.
    pt_c : (k,) array_like, optional
        Centre of rotation [index units]. Default is the origin.
    seq : str, optional
        Euler axis sequence. Default is 'XYZ'.
    extrinsic : bool, optional
        If True (default), rotations are about fixed axes; if False, about
        the rotating axes (seq is lower-cased for scipy).
    rank : int, optional
        Minimum size of the matrix. Default is 2. The size is raised to 3
        for more than one angle or when pt_c is None, and to k + 1 when a
        k-dimensional pt_c is given.

    Returns
    -------
    R : (rank, rank) float32 ndarray
        Rotation matrix; with pt_c, the product T(pt_c) @ R @ T(-pt_c).
    """
    ang = np.asarray(ang)
    n_ang = ang.size

    # A 3-D rotation, or a 2-D rotation with a translation, needs rank 3
    if n_ang > 1 or pt_c is None:
        rank = max(rank, 3)
    if pt_c is not None:
        rank = max(rank, np.asarray(pt_c).size + 1)

    if not extrinsic:
        seq = seq.lower()
    seq = seq[(3 - n_ang):]                  # the last n_ang axes

    R = Rotation.from_euler(seq, ang, degrees=False)
    R = affine_to_rank(R.as_matrix().squeeze().astype(np.float32), rank)

    if pt_c is None:
        return R
    T = translation_matrix(pt_c, rank=rank)
    return T @ R @ np.linalg.inv(T)


def scale_matrix(scale, pt_c=None, rank=None):
    """
    Return an affine scaling matrix, optionally about a centre.

    Parameters
    ----------
    scale : float or (k,) array_like
        Scale factor per axis: below 1 shrinks, above 1 enlarges.
    pt_c : (k,) array_like, optional
        Fixed point of the scaling [index units]. Default is the origin.
    rank : int, optional
        Size of the matrix. Default is k + 1.

    Returns
    -------
    S : (rank, rank) ndarray
        diag(scale, 1) with the translation (1 - scale)*pt_c that keeps pt_c
        fixed.
    """
    scale = np.asarray(scale)
    if rank is None:
        rank = scale.size + 1

    if pt_c is None:
        t_vec = np.zeros(scale.size)
    else:
        t_vec = np.asarray(pt_c, dtype=float)*(1.0 - scale)

    return translation_matrix(t_vec, rank=rank) @ np.diag(np.append(scale, 1))


def index_coords(shape, homogeneous=False):
    """
    Return the index coordinates of every element of an array.

    Parameters
    ----------
    shape : tuple of int
        Array shape, 1 to 3 dimensions.
    homogeneous : bool, optional
        If True, append a row of ones so affine matrices apply directly.
        Default is False.

    Returns
    -------
    coords : float32 ndarray
        Shape shape[:-1] + (k, shape[-1]) with k = len(shape), or k + 1 when
        homogeneous. coords[..., j, :] holds coordinate j.

    Raises
    ------
    ValueError
        If shape has more than 3 dimensions.
    """
    shape = tuple(shape)
    if not 1 <= len(shape) <= 3:
        raise ValueError(f"shape: expected 1 to 3 dimensions, got {shape}")

    coords = np.mgrid[tuple(slice(n) for n in shape)].astype(np.float32)
    if homogeneous:
        coords = np.concatenate(
            [coords, np.ones((1,) + shape, dtype=np.float32)], axis=0)

    return np.ascontiguousarray(np.moveaxis(coords, 0, -2))


def resample(arr, coords, order=1):
    """
    Return an array sampled at (transformed) index coordinates.

    Parameters
    ----------
    arr : ndarray
        Array to sample.
    coords : ndarray
        Coordinates in the layout of index_coords, homogeneous (the last
        coordinate row is dropped).
    order : int, optional
        Spline order of the interpolation. Default is 1 (linear).

    Returns
    -------
    out : ndarray
        arr at each coordinate; 0 outside arr.
    """
    coords = np.ascontiguousarray(np.moveaxis(coords, -2, 0)[:-1, ...])
    return map_coordinates(arr, coords, order=order, mode='constant',
                           cval=0.0)
