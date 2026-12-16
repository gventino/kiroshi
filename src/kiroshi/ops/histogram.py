"""Histograms and contrast."""

import cv2
import numpy as np
from numpy.typing import NDArray

from kiroshi.array import to_uint8
from kiroshi.backend import device_aware
from kiroshi.types import Gray, Mask


@device_aware
def histogram(
    gray: Gray, bins: int = 256, value_range: tuple[float, float] = (0, 256), valid: Mask | None = None
) -> NDArray[np.float64]:
    """Counts per bin, optionally only over `valid` pixels."""
    values = gray[valid] if valid is not None else gray.ravel()
    counts, _ = np.histogram(values, bins=bins, range=value_range)
    return counts.astype(np.float64)


@device_aware
def cumulative(gray: Gray, bins: int = 256, value_range: tuple[float, float] = (0, 256)) -> NDArray[np.float64]:
    """Cumulative distribution in [0, 1]."""
    counts = histogram(gray, bins, value_range)
    return np.cumsum(counts) / max(counts.sum(), 1)


@device_aware
def equalize(gray: Gray) -> Gray:
    """Global histogram equalization (8 bits)."""
    return np.asarray(cv2.equalizeHist(to_uint8(gray)))


@device_aware
def clahe(gray: Gray, clip: float = 2.0, tiles: int = 8) -> Gray:
    """Contrast-limited adaptive equalization on `tiles` x `tiles` regions (8 bits)."""
    return np.asarray(cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(to_uint8(gray)))


@device_aware
def back_project(
    gray: Gray, model: NDArray[np.float64], value_range: tuple[float, float] = (0, 256)
) -> NDArray[np.float64]:
    """Each pixel replaced by the (normalized) value of `model`'s bin it falls in: how typical it is of the model."""
    bins = len(model)
    index = np.clip(((gray - value_range[0]) / (value_range[1] - value_range[0]) * bins).astype(int), 0, bins - 1)
    return (model / max(model.max(), 1e-12))[index]
