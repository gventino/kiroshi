"""Contours as (N, 2) float arrays of (x, y): extraction, measures, resampling and smoothing."""

import cv2
import numpy as np
from numpy.typing import NDArray

from kiroshi.backend import device_aware
from kiroshi.ops._cv import mask_to_cv
from kiroshi.types import Contour, Mask

_FULL_TURN = 2 * np.pi


@device_aware
def find_all(mask: Mask) -> list[Contour]:
    """External contours of every component, largest first."""
    found, _ = cv2.findContours(mask_to_cv(mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = [np.asarray(c, np.float64).reshape(-1, 2) for c in found]
    return sorted(contours, key=area, reverse=True)


@device_aware
def find(mask: Mask) -> Contour | None:
    """External contour of the largest component, or `None` for an empty mask."""
    contours = find_all(mask)
    return contours[0] if contours else None


@device_aware
def area(contour: Contour) -> float:
    return float(cv2.contourArea(contour.astype(np.float32)))


@device_aware
def perimeter(contour: Contour, closed: bool = True) -> float:
    return float(cv2.arcLength(contour.astype(np.float32), closed))


@device_aware
def centroid(contour: Contour) -> tuple[float, float]:
    """(x, y) centroid of the enclosed area (mean of the points for degenerate contours)."""
    moments = cv2.moments(contour.astype(np.float32))
    if moments["m00"] == 0:
        x, y = contour.mean(axis=0)
        return float(x), float(y)
    return moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]


@device_aware
def bounding_box(contour: Contour) -> tuple[int, int, int, int]:
    """(x, y, width, height)."""
    x, y, width, height = cv2.boundingRect(contour.astype(np.float32))
    return int(x), int(y), int(width), int(height)


@device_aware
def convex_hull(contour: Contour) -> Contour:
    return np.asarray(cv2.convexHull(contour.astype(np.float32)), np.float64).reshape(-1, 2)


@device_aware
def approximate(contour: Contour, epsilon: float) -> Contour:
    """Douglas-Peucker simplification with tolerance `epsilon` pixels."""
    return np.asarray(cv2.approxPolyDP(contour.astype(np.float32), epsilon, closed=True), np.float64).reshape(-1, 2)


@device_aware
def resample(contour: Contour, points: int) -> Contour:
    """`points` points equally spaced along the closed contour's arc length."""
    closed = np.vstack([contour, contour[:1]])
    steps: NDArray[np.float64] = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    lengths = np.concatenate([np.zeros(1), np.cumsum(steps)])
    targets = np.linspace(0, float(lengths[-1]), points, endpoint=False)
    return np.column_stack([np.interp(targets, lengths, closed[:, i]) for i in range(2)])


@device_aware
def smooth_fourier(contour: Contour, harmonics: int) -> Contour:
    """Keeps only the `harmonics` lowest frequencies of the closed contour (no shrinking, unlike blurring)."""
    spectrum = np.fft.fft(contour[:, 0] + 1j * contour[:, 1])
    frequencies = np.fft.fftfreq(len(contour), d=1 / len(contour))
    spectrum[np.abs(frequencies) > harmonics] = 0
    smoothed = np.fft.ifft(spectrum)
    return np.column_stack([np.real(smoothed), np.imag(smoothed)]).astype(np.float64)


@device_aware
def smooth_gaussian(contour: Contour, sigma: float) -> Contour:
    """Circular Gaussian smoothing of the coordinates (shrinks convex shapes slightly)."""
    radius = max(1, int(3 * sigma))
    offsets = np.arange(-radius, radius + 1)
    weights = np.exp(-(offsets**2) / (2 * sigma**2))
    weights /= weights.sum()
    padded = np.vstack([contour[-radius:], contour, contour[:radius]])
    return np.column_stack([np.convolve(padded[:, i], weights, mode="valid") for i in range(2)]).astype(np.float64)


@device_aware
def to_mask(contour: Contour, shape: tuple[int, ...]) -> Mask:
    """Filled contour as a mask of `shape` (height, width)."""
    canvas = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(canvas, [np.round(contour).astype(np.int32)], 255)
    return canvas > 0
