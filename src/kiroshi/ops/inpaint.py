"""Inpainting: reconstructing masked pixels from their surroundings."""

from enum import StrEnum

import cv2
import numpy as np

from kiroshi.array import to_uint8
from kiroshi.backend import device_aware
from kiroshi.ops._cv import mask_to_cv
from kiroshi.types import Image, Mask


class Method(StrEnum):
    TELEA = "telea"
    NAVIER_STOKES = "navier_stokes"


_METHODS = {Method.TELEA: cv2.INPAINT_TELEA, Method.NAVIER_STOKES: cv2.INPAINT_NS}


@device_aware
def inpaint(image: Image, mask: Mask, radius: float = 3, method: Method = Method.TELEA) -> Image:
    """Fills the `mask` pixels (8-bit result)."""
    return np.asarray(cv2.inpaint(to_uint8(image), mask_to_cv(mask), radius, _METHODS[method]))
