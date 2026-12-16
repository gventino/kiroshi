"""Classic transforms: distance, Hough, watershed and template matching."""

from enum import StrEnum

import cv2
import numpy as np
from numpy.typing import NDArray

from kiroshi.array import gray_to_rgb, to_uint8
from kiroshi.backend import device_aware
from kiroshi.ops._cv import mask_to_cv
from kiroshi.types import Gray, Image, Mask


class Matching(StrEnum):
    CORRELATION = "correlation"  # normalized cross-correlation (higher is better)
    SQUARED_DIFFERENCE = "squared_difference"  # normalized SSD (lower is better)


_MATCHING = {Matching.CORRELATION: cv2.TM_CCOEFF_NORMED, Matching.SQUARED_DIFFERENCE: cv2.TM_SQDIFF_NORMED}


@device_aware
def distance(mask: Mask) -> NDArray[np.float32]:
    """Euclidean distance from each foreground pixel to the nearest background pixel."""
    return np.asarray(cv2.distanceTransform(mask_to_cv(mask), cv2.DIST_L2, cv2.DIST_MASK_PRECISE), np.float32)


@device_aware
def hough_lines(edges: Mask, votes: int = 50, min_length: float = 30, max_gap: float = 5) -> NDArray[np.int32]:
    """Line segments (N, 4) of (x1, y1, x2, y2) from an edge mask (probabilistic Hough)."""
    lines = cv2.HoughLinesP(mask_to_cv(edges), 1, np.pi / 180, votes, minLineLength=min_length, maxLineGap=max_gap)
    return np.zeros((0, 4), np.int32) if lines is None else np.asarray(lines, np.int32).reshape(-1, 4)


@device_aware
def hough_circles(
    gray: Gray, min_distance: float = 20, edge: float = 100, votes: float = 30, radii: tuple[int, int] = (0, 0)
) -> NDArray[np.float32]:
    """Circles (N, 3) of (x, y, radius); `edge` is Canny's high threshold, `votes` the accumulator threshold."""
    circles = cv2.HoughCircles(
        to_uint8(gray),
        cv2.HOUGH_GRADIENT,
        1,
        min_distance,
        param1=edge,
        param2=votes,
        minRadius=radii[0],
        maxRadius=radii[1],
    )
    return np.zeros((0, 3), np.float32) if circles is None else np.asarray(circles, np.float32).reshape(-1, 3)


@device_aware
def watershed(image: Image, markers: NDArray[np.int32]) -> NDArray[np.int32]:
    """Watershed flooding from `markers` (0 = unknown, 1..n = seeds); boundaries come out as -1."""
    labels = markers.astype(np.int32).copy()
    cv2.watershed(to_uint8(gray_to_rgb(image)), labels)
    return labels


@device_aware
def match_template(image: Image, template: Image, method: Matching = Matching.CORRELATION) -> NDArray[np.float32]:
    """Score of the template at each top-left position."""
    return np.asarray(cv2.matchTemplate(image, template, _MATCHING[method]), np.float32)


@device_aware
def best_match(image: Image, template: Image, method: Matching = Matching.CORRELATION) -> tuple[int, int, float]:
    """(x, y, score) of the template's best top-left position."""
    scores = match_template(image, template, method)
    low, high, low_at, high_at = cv2.minMaxLoc(scores)
    x, y = low_at if method == Matching.SQUARED_DIFFERENCE else high_at
    return int(x), int(y), float(low if method == Matching.SQUARED_DIFFERENCE else high)
