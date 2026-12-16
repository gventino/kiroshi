"""Smoothing, denoising and sharpening."""

import cv2
import numpy as np

from kiroshi.array import is_color, to_uint8
from kiroshi.backend import device_aware
from kiroshi.ops._cv import odd
from kiroshi.types import Image

_FLOAT_MEDIAN_MAX = 5  # OpenCV's median filter accepts floats only up to 5x5


@device_aware
def gaussian(image: Image, sigma: float, size: int = 0) -> Image:
    """Gaussian blur; `size=0` derives the kernel size from `sigma`."""
    kernel = (odd(size), odd(size)) if size else (0, 0)
    return np.asarray(cv2.GaussianBlur(image, kernel, sigma))


@device_aware
def median(image: Image, size: int) -> Image:
    """Median filter. Large kernels on float images are computed in 8 bits and rescaled."""
    size = odd(size)
    if image.dtype != np.uint8 and size > _FLOAT_MEDIAN_MAX:
        return np.asarray(cv2.medianBlur(to_uint8(image), size)).astype(image.dtype) / 255
    return np.asarray(cv2.medianBlur(image, size))


@device_aware
def box(image: Image, size: int) -> Image:
    """Mean of a `size` x `size` neighbourhood."""
    return np.asarray(cv2.blur(image, (size, size)))


@device_aware
def bilateral(image: Image, diameter: int = 9, sigma_color: float = 75, sigma_space: float = 75) -> Image:
    """Edge-preserving smoothing."""
    return np.asarray(cv2.bilateralFilter(image, diameter, sigma_color, sigma_space))


@device_aware
def denoise(image: Image, strength: float = 10) -> Image:
    """Non-local means denoising (8-bit images)."""
    pixels = to_uint8(image)
    if is_color(pixels):
        return np.asarray(cv2.fastNlMeansDenoisingColored(pixels, None, strength, strength))
    return np.asarray(cv2.fastNlMeansDenoising(pixels, None, strength))


@device_aware
def sharpen(image: Image, sigma: float = 1.0, amount: float = 1.0) -> Image:
    """Unsharp masking: `image + amount * (image - blurred)`, in the image's dtype."""
    blurred = gaussian(image, sigma)
    return np.asarray(cv2.addWeighted(image, 1 + amount, blurred, -amount, 0))
