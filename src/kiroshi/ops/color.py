"""Color spaces and channels."""

from enum import StrEnum

import cv2
import numpy as np

from kiroshi.array import is_color
from kiroshi.backend import device_aware
from kiroshi.types import Gray, Image


class Space(StrEnum):
    RGB = "rgb"
    GRAY = "gray"
    HSV = "hsv"
    LAB = "lab"
    YCRCB = "ycrcb"


class Channel(StrEnum):
    RED = "red"
    GREEN = "green"
    BLUE = "blue"
    HUE = "hue"
    SATURATION = "saturation"
    VALUE = "value"
    LIGHTNESS = "lightness"
    GREEN_RED = "green_red"  # Lab a*
    BLUE_YELLOW = "blue_yellow"  # Lab b*


_FROM_RGB = {
    Space.GRAY: cv2.COLOR_RGB2GRAY,
    Space.HSV: cv2.COLOR_RGB2HSV,
    Space.LAB: cv2.COLOR_RGB2LAB,
    Space.YCRCB: cv2.COLOR_RGB2YCrCb,
}
_TO_RGB = {
    Space.GRAY: cv2.COLOR_GRAY2RGB,
    Space.HSV: cv2.COLOR_HSV2RGB,
    Space.LAB: cv2.COLOR_LAB2RGB,
    Space.YCRCB: cv2.COLOR_YCrCb2RGB,
}
_CHANNELS = {
    Channel.RED: (Space.RGB, 0),
    Channel.GREEN: (Space.RGB, 1),
    Channel.BLUE: (Space.RGB, 2),
    Channel.HUE: (Space.HSV, 0),
    Channel.SATURATION: (Space.HSV, 1),
    Channel.VALUE: (Space.HSV, 2),
    Channel.LIGHTNESS: (Space.LAB, 0),
    Channel.GREEN_RED: (Space.LAB, 1),
    Channel.BLUE_YELLOW: (Space.LAB, 2),
}


@device_aware
def convert(image: Image, space: Space) -> Image:
    """RGB image in another color space (OpenCV's ranges: for `uint8` HSV, hue goes up to 180)."""
    if space == Space.RGB:
        return image
    return np.asarray(cv2.cvtColor(image, _FROM_RGB[space]))


@device_aware
def to_rgb(image: Image, space: Space) -> Image:
    """Back from `space` to RGB."""
    if space == Space.RGB:
        return image
    return np.asarray(cv2.cvtColor(image, _TO_RGB[space]))


@device_aware
def to_gray(image: Image) -> Gray:
    """Luminance of an RGB image (gray images are returned unchanged)."""
    return convert(image, Space.GRAY) if is_color(image) else image


@device_aware
def channel(image: Image, name: Channel) -> Gray:
    """One channel of an RGB image, converting to the channel's color space first."""
    space, index = _CHANNELS[name]
    return np.ascontiguousarray(convert(image, space)[..., index])
