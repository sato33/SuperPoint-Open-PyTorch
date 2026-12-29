"""OpenCV mutual nearest-neighbor descriptor matching."""
import cv2
import numpy as np


def mutual_nearest_matches(descriptors0: np.ndarray, descriptors1: np.ndarray
                           ) -> tuple[np.ndarray, np.ndarray]:
    """Return BF L2 cross-check matches ordered by query then train index.

    Raise ValueError if the inputs cannot be converted to finite float32
    matrices with the same positive descriptor width.
    """
    try:
        first = np.asarray(descriptors0, dtype=np.float32)
        second = np.asarray(descriptors1, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("MNN descriptor arrays must be convertible to float32") from error
    if (first.ndim != 2 or second.ndim != 2
            or first.shape[1] == 0 or first.shape[1] != second.shape[1]
            or not np.isfinite(first).all() or not np.isfinite(second).all()):
        raise ValueError("MNN descriptor arrays must be finite NxD and MxD with the same positive D")
    if not len(first) or not len(second):
        return np.empty((0, 2), dtype=np.int64), np.empty(0, dtype=np.float32)
    matches = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True).match(
        np.ascontiguousarray(first), np.ascontiguousarray(second))
    matches = sorted(matches, key=lambda row: (row.queryIdx, row.trainIdx))
    indices = np.asarray([(row.queryIdx, row.trainIdx) for row in matches], dtype=np.int64).reshape(-1, 2)
    distances = np.asarray([row.distance for row in matches], dtype=np.float32)
    return indices, distances
