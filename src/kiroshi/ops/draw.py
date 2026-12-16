"""Drawing on images. Every function returns a new RGB `uint8` image; colors are RGB tuples."""

import cv2
import numpy as np

from kiroshi.array import gray_to_rgb, to_uint8
from kiroshi.backend import device_aware, xp_of
from kiroshi.ops._cv import mask_to_cv
from kiroshi.types import Contour, Image, Mask

type Color = tuple[int, int, int]


class Palette:
    """Okabe-Ito colors, safe for color-blind readers."""

    ORANGE: Color = (230, 159, 0)
    SKY_BLUE: Color = (86, 180, 233)
    GREEN: Color = (0, 158, 115)
    YELLOW: Color = (240, 228, 66)
    BLUE: Color = (0, 114, 178)
    VERMILION: Color = (213, 94, 0)
    PURPLE: Color = (204, 121, 167)
    BLACK: Color = (0, 0, 0)
    WHITE: Color = (255, 255, 255)


def canvas(image: Image) -> Image:
    """RGB `uint8` copy to draw on."""
    pixels = gray_to_rgb(to_uint8(image))
    return xp_of(pixels).ascontiguousarray(pixels).copy()


def _point(xy: tuple[float, float]) -> tuple[int, int]:
    return round(xy[0]), round(xy[1])


@device_aware
def line(
    image: Image,
    start: tuple[float, float],
    end: tuple[float, float],
    color: Color = Palette.ORANGE,
    thickness: int = 2,
) -> Image:
    result = canvas(image)
    cv2.line(result, _point(start), _point(end), color, thickness, cv2.LINE_AA)
    return result


@device_aware
def rectangle(image: Image, box: tuple[int, int, int, int], color: Color = Palette.ORANGE, thickness: int = 2) -> Image:
    """Box (x, y, width, height); `thickness=-1` fills it."""
    result = canvas(image)
    x, y, width, height = box
    cv2.rectangle(result, (x, y), (x + width, y + height), color, thickness, cv2.LINE_AA)
    return result


@device_aware
def circle(
    image: Image, center: tuple[float, float], radius: float, color: Color = Palette.ORANGE, thickness: int = 2
) -> Image:
    result = canvas(image)
    cv2.circle(result, _point(center), round(radius), color, thickness, cv2.LINE_AA)
    return result


@device_aware
def polyline(
    image: Image, contour: Contour, color: Color = Palette.YELLOW, thickness: int = 2, closed: bool = True
) -> Image:
    result = canvas(image)
    cv2.polylines(result, [np.round(contour).astype(np.int32)], closed, color, thickness, cv2.LINE_AA)
    return result


@device_aware
def text(
    image: Image, label: str, origin: tuple[float, float], color: Color = Palette.WHITE, scale: float = 1.0
) -> Image:
    """Text with its baseline starting at `origin` (x, y); the stroke grows with `scale`."""
    result = canvas(image)
    thickness = max(1, round(2 * scale))
    cv2.putText(result, label, _point(origin), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
    return result


@device_aware
def overlay(image: Image, mask: Mask, color: Color = Palette.GREEN, alpha: float = 0.45) -> Image:
    """Mask painted over the image with transparency `alpha`."""
    result = canvas(image)
    tint = np.array(color, np.float32)
    result[mask] = np.round((1 - alpha) * result[mask] + alpha * tint).astype(np.uint8)
    return result


@device_aware
def outline(image: Image, mask: Mask, color: Color = Palette.YELLOW, thickness: int = 2) -> Image:
    """Outer contours of the mask's components."""
    result = canvas(image)
    found, _ = cv2.findContours(mask_to_cv(mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(result, found, -1, color, thickness, cv2.LINE_AA)
    return result
