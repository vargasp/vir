"""
Estimate a homography between two images from matched SIFT features
(OpenCV), and draw the matches.

Moved out of vir in the 2026 reset: it needs OpenCV (opencv-python), which
is not a vir dependency. These were the two commented-out drafts at the end
of the old vir/comp_vision.py; the code is unchanged apart from names,
constants and the exceptions. It has not been run since the reset.

OpenCV works in (column, row) coordinates. To warp with vir, swap the first
two coordinates:

    P = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]])
    img_reg = vir.affine.warp_homography(img1, P @ H @ P)
"""

import cv2
import numpy as np

MIN_MATCH_COUNT = 10           # matches needed for a homography
MIN_DIST_RATIO = 0.7           # Lowe's ratio test
RANSAC_REPROJ_THRESHOLD = 5.0  # [pixels]


def _match_features(img1, img2):
    """Return 8-bit images, keypoints and matches passing the ratio test."""
    img1 = cv2.normalize(img1, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")
    img2 = cv2.normalize(img2, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")

    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(img1, None)
    kp2, des2 = sift.detectAndCompute(img2, None)

    flann_index_kdtree = 0
    flann = cv2.FlannBasedMatcher(dict(algorithm=flann_index_kdtree, trees=5),
                                  dict(checks=50))
    matches = flann.knnMatch(des1, des2, k=2)
    good = [m for m, n in matches if m.distance < MIN_DIST_RATIO*n.distance]

    if len(good) <= MIN_MATCH_COUNT:
        raise ValueError(f"not enough matches: {len(good)}/{MIN_MATCH_COUNT}")
    return img1, img2, kp1, kp2, good


def _homography(kp1, kp2, good):
    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    return cv2.findHomography(src_pts, dst_pts, cv2.RANSAC,
                              RANSAC_REPROJ_THRESHOLD)


def homography_from_features(img1, img2):
    """
    Return the homography mapping img1 onto img2 from SIFT matches.

    Parameters
    ----------
    img1, img2 : (n0, n1) ndarray
        Images (any range; rescaled to 8 bits for OpenCV).

    Returns
    -------
    H : (3, 3) ndarray
        Homography in OpenCV (column, row) coordinates.

    Raises
    ------
    ValueError
        If MIN_MATCH_COUNT or fewer matches pass the ratio test.
    """
    _, _, kp1, kp2, good = _match_features(img1, img2)
    H, _ = _homography(kp1, kp2, good)
    return H


def draw_feature_matches(img1, img2):
    """
    Return an image of the inlier matches, with img1's outline drawn on
    img2 where the homography puts it.

    Parameters
    ----------
    img1, img2 : (n0, n1) ndarray
        Images (any range; rescaled to 8 bits for OpenCV).

    Returns
    -------
    out : ndarray
        img1 and img2 side by side with the inlier matches in green.
    """
    img1, img2, kp1, kp2, good = _match_features(img1, img2)
    H, mask = _homography(kp1, kp2, good)

    h, w = img1.shape
    pts = np.float32([[0, 0], [0, h - 1], [w - 1, h - 1],
                      [w - 1, 0]]).reshape(-1, 1, 2)
    dst = cv2.perspectiveTransform(pts, H)
    img2 = cv2.polylines(img2, [np.int32(dst)], True, 255, 3, cv2.LINE_AA)

    draw_params = dict(matchColor=(0, 255, 0), singlePointColor=None,
                       matchesMask=mask.ravel().tolist(), flags=2)
    return cv2.drawMatches(img1, kp1, img2, kp2, good, None, **draw_params)
