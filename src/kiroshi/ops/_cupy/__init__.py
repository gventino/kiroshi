"""CuPy implementations of `ops`, registered on import (by `ko.backend.get("cupy")`, never directly).

Operations not listed here run on the CPU when given CuPy arrays (see `kiroshi.backend`). The choice
follows the benchmark in DESIGN.md (section 10): an operation gets a GPU version when it is faster there and
OpenCV's result can be reproduced.
"""

from kiroshi.ops._cupy import color, edges, filters, morph, regions, threshold

__all__ = ["color", "edges", "filters", "morph", "regions", "threshold"]
