"""Conversions between kiroshi's conventions and what OpenCV expects."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from kiroshi.array import UINT8_MAX
from kiroshi.types import Mask


def mask_to_cv(mask: Mask) -> NDArray[np.uint8]:
    """Boolean mask as OpenCV's 0/255 `uint8`."""
    return mask.astype(np.uint8) * UINT8_MAX


def mask_from_cv(array: NDArray[Any]) -> Mask:
    return np.asarray(array) > 0


def odd(size: int) -> int:
    """Kernel sizes must be odd: even sizes are rounded up."""
    return size if size % 2 else size + 1
