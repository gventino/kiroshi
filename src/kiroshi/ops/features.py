"""Keypoints, descriptor matching and homographies."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from kiroshi.array import to_uint8
from kiroshi.backend import device_aware
from kiroshi.types import Gray, Points


class Detector(StrEnum):
    ORB = "orb"
    SIFT = "sift"


_BINARY = frozenset({Detector.ORB})  # matched with the Hamming distance


@dataclass(frozen=True)
class Keypoints:
    points: Points  # (N, 2) of (x, y)
    descriptors: NDArray[Any]  # (N, D)
    detector: Detector

    def __len__(self) -> int:
        return len(self.points)


def _create(detector: Detector, limit: int) -> Any:
    if detector == Detector.ORB:
        return cv2.ORB.create(nfeatures=limit)
    return cv2.SIFT.create(nfeatures=limit)


@device_aware
def detect(gray: Gray, detector: Detector = Detector.ORB, limit: int = 1000) -> Keypoints:
    """Keypoints and descriptors (at most `limit`)."""
    found, descriptors = _create(detector, limit).detectAndCompute(to_uint8(gray), None)
    points = np.array([point.pt for point in found], np.float64).reshape(-1, 2)
    return Keypoints(points, np.asarray(descriptors) if found else np.zeros((0, 0)), detector)


@device_aware
def match(a: Keypoints, b: Keypoints, ratio: float = 0.75) -> NDArray[np.int64]:
    """Index pairs (N, 2) of matches from `a` to `b` that pass Lowe's ratio test."""
    if min(len(a), len(b)) < 2:  # the ratio test needs two neighbours
        return np.zeros((0, 2), np.int64)
    norm = cv2.NORM_HAMMING if a.detector in _BINARY else cv2.NORM_L2
    pairs = cv2.BFMatcher(norm).knnMatch(a.descriptors, b.descriptors, k=2)
    good = [(m.queryIdx, m.trainIdx) for m, n in pairs if m.distance < ratio * n.distance]
    return np.array(good, np.int64).reshape(-1, 2)


@device_aware
def homography(source: Points, target: Points, threshold: float = 3.0) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """3x3 homography mapping `source` to `target` (RANSAC) and the inlier flags."""
    matrix, inliers = cv2.findHomography(source.astype(np.float32), target.astype(np.float32), cv2.RANSAC, threshold)
    found = np.asarray(matrix)  # OpenCV returns None (despite its stubs) when no homography is found
    if found.shape != (3, 3):
        raise ValueError("homography not found: not enough consistent point pairs")
    return found.astype(np.float64), np.asarray(inliers).ravel().astype(bool)
