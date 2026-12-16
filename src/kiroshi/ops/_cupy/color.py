"""Color channels on the GPU, with OpenCV's fixed-point arithmetic for `uint8`."""

from collections.abc import Callable
from typing import Any

import numpy as np

from kiroshi.backend import implements
from kiroshi.ops import color
from kiroshi.ops._cupy._common import cp
from kiroshi.ops.color import Channel

_COLOR_DIMS = 3
_COLOR_CHANNELS = (3, 4)
_GRAY_WEIGHTS = (9798, 19235, 3735)
_GRAY_SHIFT = 15
_HSV_SHIFT = 12


def _is_rgb(image: Any, dtypes: tuple[type, ...]) -> bool:
    return image.ndim == _COLOR_DIMS and image.shape[-1] in _COLOR_CHANNELS and image.dtype in dtypes


@implements(color.to_gray)
def to_gray(image: Any) -> Any:
    if image.ndim == 2:
        return image
    if not _is_rgb(image, (np.uint8, np.float32, np.float64)):
        return NotImplemented
    return _gray_uint8(image) if image.dtype == np.uint8 else _gray_float(image)


def _gray_uint8(image: Any) -> Any:
    red, green, blue = (image[..., index].astype(cp.int32) * weight for index, weight in enumerate(_GRAY_WEIGHTS))
    return ((red + green + blue + (1 << (_GRAY_SHIFT - 1))) >> _GRAY_SHIFT).astype(cp.uint8)


def _gray_float(image: Any) -> Any:
    return (image[..., 0] * 0.299 + image[..., 1] * 0.587 + image[..., 2] * 0.114).astype(image.dtype)


@implements(color.channel)
def channel(image: Any, name: Channel) -> Any:
    extract = _EXTRACTORS.get(name)
    if extract is None or not _is_rgb(image, (np.uint8, np.float32)):
        return NotImplemented
    return extract(image)


def _saturation(image: Any) -> Any:
    high, low = image[..., :3].max(axis=-1), image[..., :3].min(axis=-1)
    if image.dtype != np.uint8:
        return (high - low) / (cp.abs(high) + np.finfo(np.float32).eps)
    levels = cp.arange(256, dtype=cp.float64)
    divisors = cp.where(levels > 0, cp.rint((255 << _HSV_SHIFT) / cp.maximum(levels, 1)), 0).astype(cp.int32)
    spread = (high - low).astype(cp.int32)
    return ((spread * divisors[high] + (1 << (_HSV_SHIFT - 1))) >> _HSV_SHIFT).astype(cp.uint8)


_EXTRACTORS: dict[Channel, Callable[[Any], Any]] = {
    Channel.RED: lambda image: cp.ascontiguousarray(image[..., 0]),
    Channel.GREEN: lambda image: cp.ascontiguousarray(image[..., 1]),
    Channel.BLUE: lambda image: cp.ascontiguousarray(image[..., 2]),
    Channel.VALUE: lambda image: image[..., :3].max(axis=-1),
    Channel.SATURATION: _saturation,
}
