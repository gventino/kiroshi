"""Thresholding and region growing: gray images in, boolean masks out."""

from enum import StrEnum

import cv2
import numpy as np

from kiroshi.array import to_uint8
from kiroshi.backend import device_aware
from kiroshi.ops._cv import mask_from_cv, odd
from kiroshi.types import Gray, Mask

_FLOOD_VALUE = 255
_FLOOD_FLAGS = 4 | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | (_FLOOD_VALUE << 8)


class Adaptive(StrEnum):
    MEAN = "mean"
    GAUSSIAN = "gaussian"


_ADAPTIVE = {Adaptive.MEAN: cv2.ADAPTIVE_THRESH_MEAN_C, Adaptive.GAUSSIAN: cv2.ADAPTIVE_THRESH_GAUSSIAN_C}


def fixed(gray: Gray, value: float, above: bool = True) -> Mask:
    """Pixels above (or not above) `value`."""
    return gray > value if above else gray <= value


@device_aware
def otsu_value(gray: Gray, valid: Mask | None = None) -> float:
    """Otsu's threshold (8-bit scale), computed only on the `valid` pixels if given."""
    pixels = to_uint8(gray)
    sample = pixels[valid].reshape(-1, 1) if valid is not None else pixels
    value, _ = cv2.threshold(sample, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(value)


def otsu(gray: Gray, valid: Mask | None = None, above: bool = True) -> Mask:
    """Otsu segmentation; pixels outside `valid` are always False."""
    mask = fixed(to_uint8(gray), otsu_value(gray, valid), above)
    return mask if valid is None else mask & valid


@device_aware
def adaptive(gray: Gray, block: int = 11, offset: float = 2, method: Adaptive = Adaptive.GAUSSIAN) -> Mask:
    """Local threshold: each pixel against the (weighted) mean of its `block` neighbourhood minus `offset`."""
    result = cv2.adaptiveThreshold(to_uint8(gray), 255, _ADAPTIVE[method], cv2.THRESH_BINARY, odd(block), offset)
    return mask_from_cv(result)


@device_aware
def region_grow(gray: Gray, seed: tuple[int, int], tolerance: float) -> Mask:
    """Connected pixels whose value is within `tolerance` of the seed's value; `seed` is (x, y)."""
    height, width = gray.shape[:2]
    flood = np.zeros((height + 2, width + 2), np.uint8)
    bounds = (tolerance,) * 4
    cv2.floodFill(to_uint8(gray).copy(), flood, seed, 0, bounds, bounds, _FLOOD_FLAGS)
    return flood[1:-1, 1:-1] > 0
