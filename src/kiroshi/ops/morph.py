"""Mathematical morphology on masks (boolean) or gray images."""

from enum import StrEnum
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from kiroshi.ops._cv import mask_from_cv, mask_to_cv
from kiroshi.types import Kernel


class Shape(StrEnum):
    RECTANGLE = "rectangle"
    ELLIPSE = "ellipse"
    CROSS = "cross"


_SHAPES = {Shape.RECTANGLE: cv2.MORPH_RECT, Shape.ELLIPSE: cv2.MORPH_ELLIPSE, Shape.CROSS: cv2.MORPH_CROSS}


def kernel(size: int, shape: Shape = Shape.ELLIPSE) -> Kernel:
    """`size` x `size` structuring element."""
    return np.asarray(cv2.getStructuringElement(_SHAPES[shape], (size, size)))


def _morph(array: NDArray[Any], operation: int, size: int, shape: Shape, iterations: int) -> NDArray[Any]:
    """Runs an OpenCV morphology operation, converting boolean masks to 0/255 and back."""
    if size <= 0:
        return array
    source = mask_to_cv(array) if array.dtype == np.bool_ else array
    result = np.asarray(cv2.morphologyEx(source, operation, kernel(size, shape), iterations=iterations))
    return mask_from_cv(result) if array.dtype == np.bool_ else result


def erode(array: NDArray[Any], size: int, shape: Shape = Shape.ELLIPSE, iterations: int = 1) -> NDArray[Any]:
    return _morph(array, cv2.MORPH_ERODE, size, shape, iterations)


def dilate(array: NDArray[Any], size: int, shape: Shape = Shape.ELLIPSE, iterations: int = 1) -> NDArray[Any]:
    return _morph(array, cv2.MORPH_DILATE, size, shape, iterations)


def opening(array: NDArray[Any], size: int, shape: Shape = Shape.ELLIPSE, iterations: int = 1) -> NDArray[Any]:
    """Erosion then dilation: removes structures smaller than the element."""
    return _morph(array, cv2.MORPH_OPEN, size, shape, iterations)


def closing(array: NDArray[Any], size: int, shape: Shape = Shape.ELLIPSE, iterations: int = 1) -> NDArray[Any]:
    """Dilation then erosion: fills gaps smaller than the element."""
    return _morph(array, cv2.MORPH_CLOSE, size, shape, iterations)


def gradient(array: NDArray[Any], size: int, shape: Shape = Shape.ELLIPSE) -> NDArray[Any]:
    """Dilation minus erosion: the outline of structures."""
    return _morph(array, cv2.MORPH_GRADIENT, size, shape, 1)


def top_hat(array: NDArray[Any], size: int, shape: Shape = Shape.ELLIPSE) -> NDArray[Any]:
    """Image minus its opening: bright details smaller than the element."""
    return _morph(array, cv2.MORPH_TOPHAT, size, shape, 1)


def black_hat(array: NDArray[Any], size: int, shape: Shape = Shape.ELLIPSE) -> NDArray[Any]:
    """Closing minus image: dark details smaller than the element (hair, for example)."""
    return _morph(array, cv2.MORPH_BLACKHAT, size, shape, 1)
