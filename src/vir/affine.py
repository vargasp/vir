"""
Affine transformation matrices (translation, rotation, scaling), 2-D
homographies (projective transforms), and resampling of an array at
transformed index coordinates.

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
    H           (3, 3)              homography: maps index coordinates
                                    (i0, i1, 1) of an image to its warped
                                    image, up to scale
    focal       float or (2,)       scale applied to centred coordinates
                                    before the rotation; sets how strongly
                                    the two tilts change perspective

Conventions
-----------
Matrices act on column vectors in homogeneous coordinates: for k spatial
dimensions a full affine matrix has rank k + 1, with the translation in
the last column. A rank-3 matrix is either a 2-D affine matrix or a 3-D
rotation without translation; rotation_matrix picks the rank from its
arguments.

index_coords returns coordinates with the coordinate axis second to last,
shape (n0, ..., n_{k-2}, rank, n_{k-1}), so that A @ coords applies A to
every voxel with one matrix product and no transposes. Affine matrices
and coordinates are float32 to keep full-volume coordinate arrays small;
homographies are float64, because the perspective division amplifies
rounding.

Homographies act on the index coordinates in array order, (i0, i1), as
images do everywhere in vir (img[ix, iy]). Their three angles rotate
about axis 0, axis 1 and the axis out of the image: the third is an
in-plane rotation, the first two tilt the image plane (perspective).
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


def rotation_matrix(ang, pt_c=None, seq='XYZ', extrinsic=False, rank=2):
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
        Euler axis sequence, either case. Default is 'XYZ'.
    extrinsic : bool, optional
        If False (default), intrinsic rotations: each about the axes as
        rotated by the ones before, R = R_1 @ R_2 @ R_3 for seq axes 1, 2,
        3. If True, extrinsic rotations about the fixed axes,
        R = R_3 @ R_2 @ R_1.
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

    # scipy: upper case is intrinsic, lower case extrinsic
    seq = seq.lower() if extrinsic else seq.upper()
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
    S : (rank, rank) float32 ndarray
        diag(scale, 1, ...) with the translation (1 - scale)*pt_c in the last
        column, which keeps pt_c fixed.
    """
    scale = np.atleast_1d(np.asarray(scale, dtype=float))
    k = scale.size
    if rank is None:
        rank = k + 1

    if pt_c is None:
        t_vec = np.zeros(k)
    else:
        t_vec = np.asarray(pt_c, dtype=float)*(1.0 - scale)

    diag = np.ones(rank)
    diag[:k] = scale
    return translation_matrix(t_vec, rank=rank) @ np.diag(diag).astype(
        np.float32)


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


# ----------------------------------------------------------------------------
# Homographies (2-D projective transforms)
# ----------------------------------------------------------------------------
def homography_matrix(t_vec=(0.0, 0.0), ang=(0.0, 0.0, 0.0), pt_c=0.0,
                      scale=1.0, focal=1.0):
    """
    Return a 2-D homography from tilts, an in-plane rotation, scaling and
    a translation.

    Parameters
    ----------
    t_vec : (2,) array_like, optional
        Translation (t0, t1), applied last [index units]. Default is
        (0, 0).
    ang : float or (3,) array_like, optional
        Rotation angles (ang0, ang1, ang2) [rad] about axis 0, axis 1 and
        the axis out of the image, applied in that order about fixed axes.
        ang2 is an in-plane rotation; ang0 and ang1 tilt the image plane. A
        single value is ang2. Default is no rotation.
    pt_c : float or (2,) array_like, optional
        Centre of the in-plane rotation and the scaling, and the point the
        tilts pivot the view about [index units]. Default is 0, the corner
        element; ((n0 - 1)/2, (n1 - 1)/2) is the image centre. Like turning
        a camera, a tilt also moves the point at pt_c.
    scale : float or (2,) array_like, optional
        Scale factor per axis. Default is 1.
    focal : float or (2,) array_like, optional
        Scale applied to the centred coordinates before the rotation and
        removed after it [1/index units]. With tilts, a larger value gives
        stronger perspective: 1/focal acts as the distance from the
        viewpoint to the image. Default is 1.

    Returns
    -------
    H : (3, 3) ndarray
        T(t_vec) @ inv(K) @ S @ R @ K, where K = diag(f0, f1, 1) @
        T(-pt_c) centres and scales the coordinates, R is the rotation,
        S = diag(s0, s1, 1) and T(.) is a translation matrix.

    Notes
    -----
    H maps input index coordinates to output ones; warp_homography uses it
    to warp an image.
    """
    t_vec = np.broadcast_to(np.asarray(t_vec, dtype=float), (2,))
    pt_c = np.broadcast_to(np.asarray(pt_c, dtype=float), (2,))
    scale = np.broadcast_to(np.asarray(scale, dtype=float), (2,))
    focal = np.broadcast_to(np.asarray(focal, dtype=float), (2,))
    ang = np.asarray(ang, dtype=float)
    if ang.size == 1:
        ang = np.array([0.0, 0.0, float(ang)])
    elif ang.size != 3:
        raise ValueError(f"ang: expected 1 or 3 angles, got {ang.size}")

    # float64 throughout: perspective division amplifies rounding
    T_c, T_t = np.identity(3), np.identity(3)
    T_c[:2, 2] = -pt_c
    T_t[:2, 2] = t_vec
    K = np.diag(np.append(focal, 1.0)) @ T_c   # centre, then scale
    S = np.diag(np.append(scale, 1.0))
    R = Rotation.from_euler('xyz', ang).as_matrix()   # extrinsic x, y, z

    return T_t @ np.linalg.inv(K) @ S @ R @ K


def warp_homography(img, H, order=1, cval=0.0):
    """
    Return a 2-D image warped by a homography.

    Parameters
    ----------
    img : (n0, n1) array_like
        Image.
    H : (3, 3) array_like
        Homography from input to output index coordinates, as from
        homography_matrix. An affine matrix (last row [0, 0, 1]) works too.
    order : int, optional
        Spline order of the interpolation. Default is 1 (linear).
    cval : float, optional
        Value outside the input image. Default is 0.

    Returns
    -------
    out : (n0, n1) ndarray
        out[i] = img[j] with (j, 1) proportional to inv(H) @ (i, 1), in
        img's float type (float64 for integer images).

    Raises
    ------
    ValueError
        If img is not 2-D or H is not 3 x 3.
    """
    img = np.asarray(img)
    if img.dtype.kind not in "fc":
        img = img.astype(float)
    H = np.asarray(H, dtype=float)
    if img.ndim != 2:
        raise ValueError(f"img: expected a 2-D image, got shape {img.shape}")
    if H.shape != (3, 3):
        raise ValueError(f"H: expected a 3 x 3 matrix, got shape {H.shape}")

    # Pull each output element back to the input, then divide by w
    coords = np.linalg.inv(H) @ index_coords(img.shape, homogeneous=True)
    coords = coords[:, :2, :]/coords[:, 2:, :]
    coords = np.ascontiguousarray(np.moveaxis(coords, -2, 0))
    # 'grid-constant' pads with cval beyond the edge elements, so edges
    # blend into cval rather than being cut off at the last sample
    return map_coordinates(img, coords, order=order, mode='grid-constant',
                           cval=cval)
