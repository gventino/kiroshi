"""Resizing, cropping, padding, flipping, rotation and warps. Boolean masks use nearest-neighbour interpolation."""

from collections.abc import Callable
from enum import StrEnum
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from kiroshi.backend import device_aware, xp_of
from kiroshi.ops._cv import mask_from_cv, mask_to_cv


class Border(StrEnum):
    CONSTANT = "constant"
    REFLECT = "reflect"
    REPLICATE = "replicate"
    WRAP = "wrap"


_BORDERS = {
    Border.CONSTANT: cv2.BORDER_CONSTANT,
    Border.REFLECT: cv2.BORDER_REFLECT_101,
    Border.REPLICATE: cv2.BORDER_REPLICATE,
    Border.WRAP: cv2.BORDER_WRAP,
}


def _interpolation(array: NDArray[Any], shrinking: bool) -> int:
    if array.dtype == np.bool_:
        return cv2.INTER_NEAREST
    return cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR


def _on_cv(array: NDArray[Any], operation: Callable[[NDArray[Any]], Any]) -> NDArray[Any]:
    """Applies an OpenCV function, converting boolean masks to 0/255 and back."""
    if array.dtype == np.bool_:
        return mask_from_cv(operation(mask_to_cv(array)))
    return np.asarray(operation(array))


@device_aware
def resize(array: NDArray[Any], size: tuple[int, int]) -> NDArray[Any]:
    """Resized to `size` = (width, height)."""
    shrinking = size[0] * size[1] < array.shape[0] * array.shape[1]
    method = _interpolation(array, shrinking)
    return _on_cv(array, lambda source: cv2.resize(source, size, interpolation=method))


@device_aware
def scale(array: NDArray[Any], factor: float) -> NDArray[Any]:
    height, width = array.shape[:2]
    return resize(array, (max(1, round(width * factor)), max(1, round(height * factor))))


@device_aware
def standardize(array: NDArray[Any], longest: int = 1024) -> NDArray[Any]:
    """Resized so that the longest side has `longest` pixels, keeping the aspect ratio."""
    return scale(array, longest / max(array.shape[:2]))


def crop(array: NDArray[Any], box: tuple[int, int, int, int]) -> NDArray[Any]:
    """Region (x, y, width, height), clipped to the image."""
    x, y, width, height = box
    return array[max(y, 0) : y + height, max(x, 0) : x + width].copy()


@device_aware
def pad(array: NDArray[Any], width: int, border: Border = Border.CONSTANT, value: float = 0) -> NDArray[Any]:
    """`width` pixels added on every side."""
    return _on_cv(
        array, lambda source: cv2.copyMakeBorder(source, width, width, width, width, _BORDERS[border], value=value)
    )


def flip(array: NDArray[Any], horizontal: bool = True, vertical: bool = False) -> NDArray[Any]:
    axes = tuple(axis for axis, on in ((1, horizontal), (0, vertical)) if on)
    return xp_of(array).flip(array, axis=axes).copy() if axes else array.copy()


def rotation_matrix(size: tuple[int, int], angle: float, scale_factor: float = 1.0) -> NDArray[np.float64]:
    """2x3 matrix rotating by `angle` degrees (counter-clockwise) around the center of an image of `size`."""
    center = (size[0] / 2, size[1] / 2)
    return np.asarray(cv2.getRotationMatrix2D(center, angle, scale_factor), np.float64)


@device_aware
def rotate(array: NDArray[Any], angle: float, scale_factor: float = 1.0) -> NDArray[Any]:
    """Rotated around the center, same output size."""
    size = (array.shape[1], array.shape[0])
    return warp_affine(array, rotation_matrix(size, angle, scale_factor), size)


@device_aware
def warp_affine(array: NDArray[Any], matrix: NDArray[Any], size: tuple[int, int] | None = None) -> NDArray[Any]:
    """Affine warp by a 2x3 matrix; `size` = (width, height) defaults to the input size."""
    target = size or (array.shape[1], array.shape[0])
    method = _interpolation(array, shrinking=False)
    return _on_cv(array, lambda source: cv2.warpAffine(source, matrix, target, flags=method))


@device_aware
def warp_perspective(array: NDArray[Any], matrix: NDArray[Any], size: tuple[int, int] | None = None) -> NDArray[Any]:
    """Perspective warp by a 3x3 homography."""
    target = size or (array.shape[1], array.shape[0])
    method = _interpolation(array, shrinking=False)
    return _on_cv(array, lambda source: cv2.warpPerspective(source, matrix, target, flags=method))
