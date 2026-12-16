"""Connected components, hole filling, region selection, moments and alignment on boolean masks."""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from kiroshi.array import UINT8_MAX
from kiroshi.backend import device_aware, xp_of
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
        xp = xp_of(self.labels)
        return xp.isin(self.labels, xp.asarray([index + 1 for index in indices], np.int32))


@device_aware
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
    return found.mask_of(int(found.areas.argmax())) if found.count else mask.copy()


def remove_small(mask: Mask, min_area: int) -> Mask:
    """Drops components smaller than `min_area` pixels."""
    found = components(mask)
    return found.mask_of(*xp_of(mask).flatnonzero(found.areas >= min_area).tolist())


@device_aware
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
    xp = xp_of(mask)
    candidates = xp.flatnonzero(found.areas >= min_fraction * found.areas.max())
    center = xp.asarray([mask.shape[1], mask.shape[0]], np.float64) / 2
    distances = xp.linalg.norm(found.centroids[candidates] - center, axis=1)
    return found.mask_of(int(candidates[distances.argmin()]))


def touching_border(mask: Mask) -> Mask:
    """The components of `mask` that touch the image border (a dermatoscope's dark vignette, for example)."""
    found = components(mask)
    labels, xp = found.labels, xp_of(mask)
    edges = xp.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    border = xp.unique(edges[edges > 0])
    return xp.isin(labels, border)


@dataclass(frozen=True)
class Moments:
    """Area, centroid and principal axes of a region."""

    area: float
    centroid: tuple[float, float]  # (x, y)
    orientation: float  # angle of the major axis, radians, counter-clockwise from the x axis (y pointing down)
    axes: tuple[float, float]  # (major, minor) lengths of the equivalent ellipse


@device_aware
def moments(mask: Mask) -> Moments:
    """Region moments; raises `ValueError` for an empty mask."""
    m = cv2.moments(mask_to_cv(mask), binaryImage=True)
    if m["m00"] == 0:
        raise ValueError("moments of an empty mask")
    centroid = (m["m10"] / m["m00"], m["m01"] / m["m00"])
    mu20, mu02, mu11 = m["mu20"] / m["m00"], m["mu02"] / m["m00"], m["mu11"] / m["m00"]
    spread = np.hypot(mu20 - mu02, 2 * mu11)
    axes = (4 * np.sqrt((mu20 + mu02 + spread) / 2), 4 * np.sqrt(max((mu20 + mu02 - spread) / 2, 0.0)))
    return Moments(m["m00"], centroid, 0.5 * np.arctan2(2 * mu11, mu20 - mu02), (float(axes[0]), float(axes[1])))


@device_aware
def align(mask: Mask) -> Mask:
    """The region cropped, with its centroid at the center of an odd square canvas and its major axis horizontal.

    The canvas side is the crop's diagonal, so no rotation cuts the region. Useful for symmetry measures.
    """
    x, y, width, height = cv2.boundingRect(mask_to_cv(mask))
    crop = mask[y : y + height, x : x + width]
    found = moments(crop)
    side = int(np.ceil(np.hypot(width, height))) | 1
    rotation = cv2.getRotationMatrix2D(found.centroid, float(np.degrees(found.orientation)), 1.0)
    rotation[:, 2] += (side - 1) / 2 - np.array(found.centroid)
    warped = cv2.warpAffine(mask_to_cv(crop), rotation, (side, side), flags=cv2.INTER_LINEAR)
    return np.asarray(warped) > UINT8_MAX // 2
