"""Synthetic images with known answers."""

import numpy as np

import kiroshi as ko
from kiroshi.types import Image, Mask


def disk(size: int = 64, radius: int = 16, center: tuple[int, int] | None = None) -> Mask:
    cy, cx = center or (size // 2, size // 2)
    y, x = np.ogrid[:size, :size]
    return (x - cx) ** 2 + (y - cy) ** 2 <= radius**2


def rgb_with_disk(size: int = 64, radius: int = 16) -> Image:
    """Dark-red disk on a light background."""
    image = np.full((size, size, 3), 220, np.uint8)
    image[disk(size, radius)] = (120, 20, 20)
    return image


def frame_with_disk() -> ko.Frame:
    return ko.Frame(image=rgb_with_disk())
