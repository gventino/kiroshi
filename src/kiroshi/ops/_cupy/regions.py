"""Connected components and hole filling on the GPU.

Statistics are computed over the foreground pixels only. Labels follow OpenCV's order: raster order of each
component's first pixel with 4-connectivity, of its first 2x2 block with 8-connectivity (OpenCV's default
algorithms label by blocks).
"""

from collections.abc import Callable
from typing import Any

import numpy as np

from kiroshi.backend import implements
from kiroshi.ops import regions
from kiroshi.ops._cupy._common import cp, ndimage

_CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)
_SQUARE = np.ones((3, 3), bool)
_ELEMENTS = {4: _CROSS, 8: _SQUARE}
_FIRST_PIXEL: dict[int, Callable[[Any, Any, int], Any]] = {
    4: lambda ys, xs, width: ys * width + xs,
    8: lambda ys, xs, width: (ys // 2) * ((width + 1) // 2) + xs // 2,
}


@implements(regions.components)
def components(mask: Any, connectivity: int = 8) -> Any:
    if connectivity not in _ELEMENTS:
        return NotImplemented
    labels, count = ndimage.label(mask, structure=cp.asarray(_ELEMENTS[connectivity]))
    ys, xs = cp.nonzero(labels)
    owners = labels[ys, xs]
    order = _opencv_order(owners, ys, xs, int(count), connectivity, mask.shape[1])
    renamed = cp.zeros(int(count) + 1, cp.int32)
    renamed[order] = cp.arange(1, int(count) + 1, dtype=cp.int32)
    areas, centroids, boxes = _measured(owners, ys, xs, int(count))
    return regions.Components(
        labels=renamed[labels], areas=areas[order], centroids=centroids[order], boxes=boxes[order]
    )


def _opencv_order(owners: Any, ys: Any, xs: Any, count: int, connectivity: int, width: int) -> Any:
    """The original labels (1 to `count`) in the order OpenCV numbers the components."""
    key = _FIRST_PIXEL[connectivity](ys, xs, width)
    first = cp.full(count + 1, cp.iinfo(cp.int64).max, cp.int64)
    cp.minimum.at(first, owners, key.astype(cp.int64))
    return 1 + cp.argsort(first[1:])


def _measured(owners: Any, ys: Any, xs: Any, count: int) -> tuple[Any, Any, Any]:
    """Areas, (x, y) centroids and (x, y, width, height) boxes, indexed by original label."""
    areas = cp.bincount(owners, minlength=count + 1)
    sums = [cp.bincount(owners, weights=values.astype(cp.float64), minlength=count + 1) for values in (xs, ys)]
    centroids = cp.stack([total / cp.maximum(areas, 1) for total in sums], axis=1)
    (low_x, high_x), (low_y, high_y) = _extremes(owners, xs, count), _extremes(owners, ys, count)
    boxes = cp.stack([low_x, low_y, high_x - low_x + 1, high_y - low_y + 1], axis=1)
    return areas.astype(cp.int32), centroids, boxes.astype(cp.int32)


def _extremes(owners: Any, values: Any, count: int) -> tuple[Any, Any]:
    low = cp.full(count + 1, cp.iinfo(cp.int64).max, cp.int64)
    high = cp.full(count + 1, -1, cp.int64)
    cp.minimum.at(low, owners, values.astype(cp.int64))
    cp.maximum.at(high, owners, values.astype(cp.int64))
    return low, high


@implements(regions.fill_holes)
def fill_holes(mask: Any) -> Any:
    background, count = ndimage.label(~mask, structure=cp.asarray(_CROSS))
    edges = [background[0], background[-1], background[:, 0], background[:, -1]]
    outside = cp.zeros(int(count) + 1, bool)
    outside[cp.concatenate(edges)] = True
    outside[0] = False
    return mask | ~outside[background]
