"""Linear smoothing on the GPU. The median filter has no implementation: CuPy's is slower than OpenCV's."""

from typing import Any

import numpy as np

from kiroshi.backend import implements
from kiroshi.ops import filters
from kiroshi.ops._cupy._common import cp, filterable, like, separable, working
from kiroshi.ops._cv import odd


def _gaussian_taps(dtype: Any, sigma: float, size: int) -> Any:
    """OpenCV's kernel: the size derived from sigma (3 sigma for `uint8`, 4 for floats) unless given."""
    width = odd(size) if size else round(sigma * (3 if dtype == np.uint8 else 4) * 2 + 1) | 1
    offsets = cp.arange(-(width // 2), width // 2 + 1, dtype=cp.float64)
    weights = cp.exp(-(offsets**2) / (2 * sigma**2))
    return (weights / weights.sum()).astype(cp.float32)


@implements(filters.gaussian)
def gaussian(image: Any, sigma: float, size: int = 0) -> Any:
    if sigma <= 0 or not filterable(image):
        return NotImplemented
    weights = _gaussian_taps(image.dtype, sigma, size)
    return like(separable(working(image), weights, weights), image)


@implements(filters.box)
def box(image: Any, size: int) -> Any:
    if not filterable(image):
        return NotImplemented
    weights = cp.full(size, 1 / size, cp.float32)
    return like(separable(working(image), weights, weights), image)


@implements(filters.sharpen)
def sharpen(image: Any, sigma: float = 1.0, amount: float = 1.0) -> Any:
    blurred = gaussian(image, sigma)
    if blurred is NotImplemented:
        return NotImplemented
    return like(working(image) * (1 + amount) - working(blurred) * amount, image)
