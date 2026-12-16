"""First derivatives on the GPU (3x3 Sobel and Scharr), with OpenCV's kernels and border."""

from typing import Any

from kiroshi.backend import implements
from kiroshi.ops import edges
from kiroshi.ops._cupy._common import cp, separable, taps

_DERIVATIVE = [-1.0, 0.0, 1.0]
_SOBEL = [1.0, 2.0, 1.0]
_SCHARR = [3.0, 10.0, 3.0]
_FIRST_ORDER = ((1, 0), (0, 1))
_SIZE = 3


def _derivative(gray: Any, dx: int, smoothing: list[float]) -> Any:
    values = gray.astype(cp.float32)
    if dx:
        return separable(values, taps(_DERIVATIVE), taps(smoothing))
    return separable(values, taps(smoothing), taps(_DERIVATIVE))


@implements(edges.sobel)
def sobel(gray: Any, dx: int = 1, dy: int = 0, size: int = _SIZE) -> Any:
    if size != _SIZE or (dx, dy) not in _FIRST_ORDER:
        return NotImplemented
    return _derivative(gray, dx, _SOBEL)


@implements(edges.scharr)
def scharr(gray: Any, dx: int = 1, dy: int = 0) -> Any:
    return _derivative(gray, dx, _SCHARR) if (dx, dy) in _FIRST_ORDER else NotImplemented


@implements(edges.magnitude)
def magnitude(gray: Any, size: int = _SIZE) -> Any:
    if size != _SIZE:
        return NotImplemented
    x, y = _derivative(gray, 1, _SOBEL), _derivative(gray, 0, _SOBEL)
    return cp.sqrt(x * x + y * y)
