"""Connected components, hole filling and region selection on boolean masks."""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from kiroshi.ops._cv import mask_to_cv
from kiroshi.types import Mask

_STATS_AREA = cv2.CC_STAT_AREA


@dataclass(frozen=True)
class Components:
    """Connected components of a mask, background excluded. Component `i` has label `i + 1`."""

    labels: NDArray[np.int32]
    areas: NDArray[np.int32]
    centroids: NDArray[np.float64]  # (N, 2) of (x, y)
    boxes: NDArray[np.int32]  # (N, 4) of (x, y, width, height)

    @property
    def count(self) -> int:
        return len(self.areas)

    def mask_of(self, *indices: int) -> Mask:
        """Mask with only the given components."""
        return np.isin(self.labels, [index + 1 for index in indices])


def components(mask: Mask, connectivity: int = 8) -> Components:
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_to_cv(mask), connectivity=connectivity)
    del count
    return Components(
        labels=np.asarray(labels, np.int32),
        areas=np.asarray(stats[1:, _STATS_AREA], np.int32),
        centroids=np.asarray(centroids[1:], np.float64),
        boxes=np.asarray(stats[1:, :4], np.int32),
    )


def largest(mask: Mask) -> Mask:
    """Only the largest component (an empty mask stays empty)."""
    found = components(mask)
    return found.mask_of(int(np.argmax(found.areas))) if found.count else mask.copy()


def remove_small(mask: Mask, min_area: int) -> Mask:
    """Drops components smaller than `min_area` pixels."""
    found = components(mask)
    return found.mask_of(*np.flatnonzero(found.areas >= min_area).tolist())


def fill_holes(mask: Mask) -> Mask:
    """Fills every background region not connected to the image border."""
    padded = np.pad(mask_to_cv(mask), 1)
    flood = np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), np.uint8)
    cv2.floodFill(padded, flood, (0, 0), 255)  # the background reachable from the border becomes 255
    holes = padded[1:-1, 1:-1] == 0
    return mask | holes


def central(mask: Mask, min_fraction: float = 0.1) -> Mask:
    """Among the components with at least `min_fraction` of the largest one's area, the closest to the center."""
    found = components(mask)
    if not found.count:
        return mask.copy()
    candidates = np.flatnonzero(found.areas >= min_fraction * found.areas.max())
    center = np.array([mask.shape[1], mask.shape[0]]) / 2
    distances = np.linalg.norm(found.centroids[candidates] - center, axis=1)
    return found.mask_of(int(candidates[np.argmin(distances)]))
