"""Morphology on the GPU, with OpenCV's border convention (pixels outside the image never erode or dilate).

Only odd sizes are implemented: their elements are symmetric, so SciPy's reflected element is OpenCV's.
"""

from collections.abc import Callable
from typing import Any

import numpy as np

from kiroshi.backend import implements
from kiroshi.ops import morph
from kiroshi.ops._cupy._common import cp, ndimage
from kiroshi.ops.morph import Operation, Shape

type _Run = Callable[[Any, Any, int], Any]


def _limits(dtype: Any) -> tuple[float, float]:
    if np.issubdtype(dtype, np.floating):
        return float("-inf"), float("inf")
    info = np.iinfo(dtype)
    return float(info.min), float(info.max)


def _erode(array: Any, element: Any, iterations: int) -> Any:
    if array.dtype == np.bool_:
        return ndimage.binary_erosion(array, element, iterations, brute_force=iterations > 1, border_value=1)
    return _repeat(ndimage.grey_erosion, array, element, iterations, _limits(array.dtype)[1])


def _dilate(array: Any, element: Any, iterations: int) -> Any:
    if array.dtype == np.bool_:
        return ndimage.binary_dilation(array, element, iterations, brute_force=iterations > 1, border_value=0)
    return _repeat(ndimage.grey_dilation, array, element, iterations, _limits(array.dtype)[0])


def _repeat(operation: Callable[..., Any], array: Any, element: Any, iterations: int, outside: float) -> Any:
    for _ in range(iterations):
        array = operation(array, footprint=element, mode="constant", cval=outside)
    return array


def _minus(a: Any, b: Any) -> Any:
    return a & ~b if a.dtype == np.bool_ else a - b


def _open(array: Any, element: Any, iterations: int) -> Any:
    return _dilate(_erode(array, element, iterations), element, iterations)


def _close(array: Any, element: Any, iterations: int) -> Any:
    return _erode(_dilate(array, element, iterations), element, iterations)


_RUNS: dict[Operation, _Run] = {
    Operation.ERODE: _erode,
    Operation.DILATE: _dilate,
    Operation.OPEN: _open,
    Operation.CLOSE: _close,
    Operation.GRADIENT: lambda a, e, n: _minus(_dilate(a, e, n), _erode(a, e, n)),
    Operation.TOP_HAT: lambda a, e, n: _minus(a, _open(a, e, n)),
    Operation.BLACK_HAT: lambda a, e, n: _minus(_close(a, e, n), a),
}


@implements(morph.morphology)
def morphology(array: Any, operation: Operation, size: int, shape: Shape = Shape.ELLIPSE, iterations: int = 1) -> Any:
    if size <= 0:
        return array
    if size % 2 == 0 or array.dtype.kind not in "buif":
        return NotImplemented
    element = cp.asarray(morph.kernel(size, shape).astype(bool))
    return _RUNS[operation](array, element, iterations)
