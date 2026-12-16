"""Frequency domain: spectra and Gaussian low/high-pass filters. They run on any backend (NumPy or CuPy)."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from kiroshi.backend import xp_of
from kiroshi.types import Gray


def spectrum(gray: Gray) -> NDArray[np.complex128]:
    """Centered 2-D Fourier transform."""
    xp = xp_of(gray)
    return xp.fft.fftshift(xp.fft.fft2(gray))


def inverse(centered: NDArray[np.complex128]) -> NDArray[np.float64]:
    """Real image back from a centered spectrum."""
    xp = xp_of(centered)
    return xp.real(xp.fft.ifft2(xp.fft.ifftshift(centered)))


def magnitude(gray: Gray) -> NDArray[np.float64]:
    """log(1 + |F|), the usual way to look at a spectrum."""
    return xp_of(gray).log1p(abs(spectrum(gray)))


def _gaussian_window(xp: Any, shape: tuple[int, ...], cutoff: float) -> NDArray[np.float64]:
    """Gaussian centered on the zero frequency; `cutoff` is a fraction of the half-size."""
    rows, cols = shape[:2]
    y, x = xp.ogrid[-(rows // 2) : rows - rows // 2, -(cols // 2) : cols - cols // 2]
    distance2 = (x / (cols / 2)) ** 2 + (y / (rows / 2)) ** 2
    return xp.exp(-distance2 / (2 * cutoff**2))


def low_pass(gray: Gray, cutoff: float = 0.1) -> NDArray[np.float64]:
    """Keeps the frequencies below `cutoff` (fraction of Nyquist), smoothly."""
    return inverse(spectrum(gray) * _gaussian_window(xp_of(gray), gray.shape, cutoff))


def high_pass(gray: Gray, cutoff: float = 0.1) -> NDArray[np.float64]:
    """Removes the frequencies below `cutoff` (fraction of Nyquist), smoothly."""
    return inverse(spectrum(gray) * (1 - _gaussian_window(xp_of(gray), gray.shape, cutoff)))
