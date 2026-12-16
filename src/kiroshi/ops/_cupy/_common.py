"""CuPy modules (typed as `Any`: CuPy ships no type information) and helpers shared by the implementations."""

from importlib import import_module
from typing import Any

import numpy as np

cp: Any = import_module("cupy")
cupyx: Any = import_module("cupyx")
ndimage: Any = import_module("cupyx.scipy.ndimage")

_FILTERED = (np.dtype(np.uint8), np.dtype(np.float32), np.dtype(np.float64))


def filterable(array: Any) -> bool:
    """Dtypes whose OpenCV filtering is reproduced: `uint8` (rounded and saturated) and floats."""
    return array.dtype in _FILTERED


def working(array: Any) -> Any:
    """Floats to compute with: `uint8` becomes `float32`, floats are kept."""
    return array.astype(cp.float32) if array.dtype == np.uint8 else array


def like(values: Any, original: Any) -> Any:
    """`values` in `original`'s dtype, rounded and saturated for `uint8` as OpenCV does."""
    if original.dtype == np.uint8:
        return cp.clip(cp.rint(values), 0, 255).astype(cp.uint8)
    return values.astype(original.dtype, copy=False)


def separable(array: Any, along_x: Any, along_y: Any) -> Any:
    """Separable correlation over the first two axes with OpenCV's default border (reflect 101)."""
    rows = ndimage.correlate1d(array, along_x, axis=1, mode="mirror")
    return ndimage.correlate1d(rows, along_y, axis=0, mode="mirror")


def taps(values: list[float]) -> Any:
    return cp.asarray(values, cp.float32)
