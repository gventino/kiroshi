"""Otsu's threshold on the GPU: the histogram is computed there, the 256 bins are searched as OpenCV does."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from kiroshi.array import to_uint8
from kiroshi.backend import implements
from kiroshi.ops import threshold
from kiroshi.ops._cupy._common import cp

_EPSILON = float(np.finfo(np.float32).eps)


@implements(threshold.otsu_value)
def otsu_value(gray: Any, valid: Any = None) -> Any:
    pixels = to_uint8(gray)
    sample = pixels[valid] if valid is not None else pixels.ravel()
    counts = cp.asnumpy(cp.bincount(sample.ravel(), minlength=256))
    return NotImplemented if counts.sum() == 0 else _otsu(counts)


def _otsu(counts: NDArray[np.int64]) -> float:
    """OpenCV's search, step by step, so that ties and rounding pick the same level."""
    total = float(counts.sum())
    mean = float(np.dot(np.arange(256), counts)) / total
    q1 = mu1 = best = 0.0
    level = 0
    for value in range(256):
        p = counts[value] / total
        mu1 *= q1
        q1 += p
        q2 = 1.0 - q1
        if min(q1, q2) < _EPSILON or max(q1, q2) > 1.0 - _EPSILON:
            continue
        mu1 = (mu1 + value * p) / q1
        spread = q1 * q2 * (mu1 - (mean - q1 * mu1) / q2) ** 2
        best, level = (spread, value) if spread > best else (best, level)
    return float(level)
