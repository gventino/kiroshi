"""Frequency domain: spectra and Gaussian low/high-pass filters."""

import numpy as np
from numpy.typing import NDArray

from kiroshi.types import Gray


def spectrum(gray: Gray) -> NDArray[np.complex128]:
    """Centered 2-D Fourier transform."""
    return np.fft.fftshift(np.fft.fft2(gray))


def inverse(centered: NDArray[np.complex128]) -> NDArray[np.float64]:
    """Real image back from a centered spectrum."""
    return np.real(np.fft.ifft2(np.fft.ifftshift(centered)))


def magnitude(gray: Gray) -> NDArray[np.float64]:
    """log(1 + |F|), the usual way to look at a spectrum."""
    return np.log1p(np.abs(spectrum(gray)))


def _gaussian_window(shape: tuple[int, ...], cutoff: float) -> NDArray[np.float64]:
    """Gaussian centered on the zero frequency; `cutoff` is a fraction of the half-size."""
    rows, cols = shape[:2]
    y, x = np.ogrid[-(rows // 2) : rows - rows // 2, -(cols // 2) : cols - cols // 2]
    distance2 = (x / (cols / 2)) ** 2 + (y / (rows / 2)) ** 2
    return np.exp(-distance2 / (2 * cutoff**2))


def low_pass(gray: Gray, cutoff: float = 0.1) -> NDArray[np.float64]:
    """Keeps the frequencies below `cutoff` (fraction of Nyquist), smoothly."""
    return inverse(spectrum(gray) * _gaussian_window(gray.shape, cutoff))


def high_pass(gray: Gray, cutoff: float = 0.1) -> NDArray[np.float64]:
    """Removes the frequencies below `cutoff` (fraction of Nyquist), smoothly."""
    return inverse(spectrum(gray) * (1 - _gaussian_window(gray.shape, cutoff)))
