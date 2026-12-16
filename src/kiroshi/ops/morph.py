"""Mathematical morphology on masks (boolean) or gray images."""

from enum import StrEnum
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from kiroshi.backend import device_aware
from kiroshi.ops._cv import mask_from_cv, mask_to_cv
from kiroshi.types import Kernel


class Shape(StrEnum):
    RECTANGLE = "rectangle"
    ELLIPSE = "ellipse"
    CROSS = "cross"


class Operation(StrEnum):
    ERODE = "erode"
    DILATE = "dilate"
    OPEN = "open"
    CLOSE = "close"
    GRADIENT = "gradient"
    TOP_HAT = "top_hat"
    BLACK_HAT = "black_hat"


_SHAPES = {Shape.RECTANGLE: cv2.MORPH_RECT, Shape.ELLIPSE: cv2.MORPH_ELLIPSE, Shape.CROSS: cv2.MORPH_CROSS}
_OPERATIONS = {
    Operation.ERODE: cv2.MORPH_ERODE,
    Operation.DILATE: cv2.MORPH_DILATE,
    Operation.OPEN: cv2.MORPH_OPEN,
    Operation.CLOSE: cv2.MORPH_CLOSE,
    Operation.GRADIENT: cv2.MORPH_GRADIENT,
    Operation.TOP_HAT: cv2.MORPH_TOPHAT,
    Operation.BLACK_HAT: cv2.MORPH_BLACKHAT,
}


def kernel(size: int, shape: Shape = Shape.ELLIPSE) -> Kernel:
    """`size` x `size` structuring element."""
    return np.asarray(cv2.getStructuringElement(_SHAPES[shape], (size, size)))


@device_aware
def morphology(
    array: NDArray[Any], operation: Operation, size: int, shape: Shape = Shape.ELLIPSE, iterations: int = 1
) -> NDArray[Any]:
    """Any morphological operation by name (the functions below are shortcuts). Boolean masks stay boolean."""
    if size <= 0:
        return array
    source = mask_to_cv(array) if array.dtype == np.bool_ else array
    found = cv2.morphologyEx(source, _OPERATIONS[operation], kernel(size, shape), iterations=iterations)
    result = np.asarray(found)
    return mask_from_cv(result) if array.dtype == np.bool_ else result


def erode(array: NDArray[Any], size: int, shape: Shape = Shape.ELLIPSE, iterations: int = 1) -> NDArray[Any]:
    return morphology(array, Operation.ERODE, size, shape, iterations)


def dilate(array: NDArray[Any], size: int, shape: Shape = Shape.ELLIPSE, iterations: int = 1) -> NDArray[Any]:
    return morphology(array, Operation.DILATE, size, shape, iterations)


def opening(array: NDArray[Any], size: int, shape: Shape = Shape.ELLIPSE, iterations: int = 1) -> NDArray[Any]:
    """Erosion then dilation: removes structures smaller than the element."""
    return morphology(array, Operation.OPEN, size, shape, iterations)


def closing(array: NDArray[Any], size: int, shape: Shape = Shape.ELLIPSE, iterations: int = 1) -> NDArray[Any]:
    """Dilation then erosion: fills gaps smaller than the element."""
    return morphology(array, Operation.CLOSE, size, shape, iterations)


def gradient(array: NDArray[Any], size: int, shape: Shape = Shape.ELLIPSE) -> NDArray[Any]:
    """Dilation minus erosion: the outline of structures."""
    return morphology(array, Operation.GRADIENT, size, shape, 1)


def top_hat(array: NDArray[Any], size: int, shape: Shape = Shape.ELLIPSE) -> NDArray[Any]:
    """Image minus its opening: bright details smaller than the element."""
    return morphology(array, Operation.TOP_HAT, size, shape, 1)


def black_hat(array: NDArray[Any], size: int, shape: Shape = Shape.ELLIPSE) -> NDArray[Any]:
    """Closing minus image: dark details smaller than the element (hair, for example)."""
    return morphology(array, Operation.BLACK_HAT, size, shape, 1)
