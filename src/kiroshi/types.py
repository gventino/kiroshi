"""Typed array aliases used across the public API.

They are plain `numpy.typing.NDArray` aliases: free at runtime, checked by pyright.
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray

type Image = NDArray[Any]
"""RGB (H, W, 3) or grayscale (H, W) image, `uint8` or `float32` in [0, 1]."""

type Gray = NDArray[Any]
"""Single-channel (H, W) image."""

type Mask = NDArray[np.bool_]
"""Boolean (H, W) mask."""

type Contour = NDArray[np.float64]
"""Closed contour as an (N, 2) array of (x, y) points."""

type Points = NDArray[np.float64]
"""(N, 2) array of (x, y) points."""

type Kernel = NDArray[Any]
"""2-D convolution or morphology kernel."""
