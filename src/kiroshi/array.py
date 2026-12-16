"""dtype, range and shape helpers. kiroshi's conventions: RGB, `uint8` or `float32` in [0, 1], boolean masks.

They run on arrays of any backend (NumPy or CuPy) and return arrays of the same backend.
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from kiroshi.backend import xp_of
from kiroshi.types import Gray, Image, Mask

UINT8_MAX = 255
_COLOR_DIMS = 3


def to_float(image: Image) -> NDArray[np.float32]:
    """`float32` in [0, 1]; `uint8` is divided by 255, floats are only cast."""
    if image.dtype == np.uint8:
        return (image / np.float32(UINT8_MAX)).astype(np.float32)
    return image.astype(np.float32, copy=False)


def to_uint8(image: Image) -> NDArray[np.uint8]:
    """`uint8` in [0, 255]: booleans become 0/255, floats in [0, 1] are scaled and rounded."""
    if image.dtype == np.uint8:
        return image
    if image.dtype == np.bool_:
        return image.astype(np.uint8) * UINT8_MAX
    xp = xp_of(image)
    return xp.round(xp.clip(image, 0, 1) * UINT8_MAX).astype(np.uint8)


def to_mask(array: NDArray[Any], threshold: float = 0) -> Mask:
    """Boolean mask: values strictly above `threshold` (masks stay as they are)."""
    return array if array.dtype == np.bool_ else array > threshold


def normalize(array: NDArray[Any]) -> NDArray[np.float32]:
    """Linearly rescaled to [0, 1] (a constant array becomes zeros)."""
    values = array.astype(np.float32)
    low, high = float(values.min()), float(values.max())
    return xp_of(values).zeros_like(values) if high == low else (values - low) / (high - low)


def is_color(image: Image) -> bool:
    return image.ndim == _COLOR_DIMS


def gray_to_rgb(gray: Gray) -> Image:
    """Repeats a single channel three times (color images are returned unchanged)."""
    return gray if is_color(gray) else xp_of(gray).repeat(gray[..., None], 3, axis=-1)


def same_size(a: NDArray[Any], b: NDArray[Any]) -> bool:
    """Same height and width (channels are ignored)."""
    return a.shape[:2] == b.shape[:2]
