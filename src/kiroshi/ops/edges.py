"""Edges and gradients."""

import cv2
import numpy as np
from numpy.typing import NDArray

from kiroshi.array import to_uint8
from kiroshi.backend import device_aware
from kiroshi.ops._cv import mask_from_cv
from kiroshi.types import Gray, Mask


@device_aware
def canny(gray: Gray, low: float = 50, high: float = 150, aperture: int = 3) -> Mask:
    """Canny edges (L2 gradient)."""
    return mask_from_cv(cv2.Canny(to_uint8(gray), low, high, apertureSize=aperture, L2gradient=True))


@device_aware
def sobel(gray: Gray, dx: int = 1, dy: int = 0, size: int = 3) -> NDArray[np.float32]:
    """Derivative of order (`dx`, `dy`)."""
    return np.asarray(cv2.Sobel(gray, cv2.CV_32F, dx, dy, ksize=size), np.float32)


@device_aware
def scharr(gray: Gray, dx: int = 1, dy: int = 0) -> NDArray[np.float32]:
    """First derivative with the more accurate 3x3 Scharr kernel (`dx + dy` must be 1)."""
    return np.asarray(cv2.Scharr(gray, cv2.CV_32F, dx, dy), np.float32)


@device_aware
def laplacian(gray: Gray, size: int = 3) -> NDArray[np.float32]:
    return np.asarray(cv2.Laplacian(gray, cv2.CV_32F, ksize=size), np.float32)


@device_aware
def magnitude(gray: Gray, size: int = 3) -> NDArray[np.float32]:
    """Gradient magnitude from Sobel derivatives."""
    return np.asarray(cv2.magnitude(sobel(gray, 1, 0, size), sobel(gray, 0, 1, size)), np.float32)
