# Frames and steps

## Frames

A `ko.Frame` is the state that flows through a pipeline. It has four fixed fields and two open ones:

| Field | Type | Holds |
| --- | --- | --- |
| `image` | `Image` | The image being processed: RGB or gray, `uint8` or float |
| `mask` | `Mask` or `None` | A boolean mask, usually the segmentation |
| `contour` | `Contour` or `None` | An `(N, 2)` array of `(x, y)` points |
| `reference` | `Mask` or `None` | A ground-truth mask, for metrics |
| `extras` | `dict[str, array]` | Any other arrays, by name (`extras.gray`, `extras.edges`) |
| `meta` | `dict[str, Any]` | Plain values: measures, labels, file names |

Frames are immutable and their arrays are read-only. Changing a frame means making a new one:

```python
import numpy as np

import kiroshi as ko
from kiroshi import ops

frame = ko.Frame(image=ko.io.read("lesion.jpg"))
gray = frame.with_extra("gray", ops.color.to_gray(frame.image))
measured = gray.with_meta(source="lesion.jpg")
masked = measured.replace(mask=gray.extra("gray") < 100)

print(masked.describe())
assert not masked.image.flags.writeable  # writing into a frame's arrays fails
```

The conventions are fixed so steps fit together: images are RGB (never BGR), masks are `bool`, points are
`(x, y)`. `ko.io.read` and `ko.io.write` convert at the edges.

### Where the arrays live

A frame's arrays may live in host memory (NumPy, the default) or on an NVIDIA GPU (CuPy; see
[GPU](gpu.md)). `frame.backend` names where the image lives, and `frame.to(name)` moves every array of the
frame (fixed fields, extras and the arrays inside `meta` values) at once, returning the frame itself when
nothing has to move:

```python
assert masked.backend == "numpy"
assert masked.to("numpy") is masked
on_gpu = masked.to("cupy") if "cupy" in ko.backend.available() else masked
print(on_gpu.backend, on_gpu.describe())
```

`describe()` marks arrays that are not in host memory (`uint8 (160, 160) on cupy`). Only NumPy arrays can be
made read-only: arrays on a GPU have no such flag, so the protection above applies to frames in host memory,
which is where every run returns its result.

## Steps from functions: `ko.apply`

Most steps are a function applied to some fields of the frame. `ko.apply(fn, **kwargs)` makes one; by
default it reads `image` and writes `image`:

```python
blur = ko.apply(ops.filters.gaussian, sigma=3)
gray = ko.apply(ops.color.to_gray).on("image", into="extras.gray")
edges = ko.apply(ops.edges.canny, low=50, high=150).on("extras.gray", into="extras.edges")
```

- `.on(*fields, into=...)` sets the inputs (positional arguments, in order) and the output field. Fields
  are `image`, `mask`, `contour`, `reference`, `extras.<name>` or `meta.<name>`.
- A trailing `?` makes an input optional: `"extras.valid?"` passes `None` when the extra is missing.
- Keyword names are checked against the function's signature when the step is built, so a typo fails
  right away.
- `.named(...)`, `.with_flag(...)` and `.configure(**changes)` return changed copies.

Any function works, not only the ones in `ops`:

```python
def invert(image: np.ndarray) -> np.ndarray:
    return 255 - image


inverted = ko.run(ko.apply(invert), frame)
```

## Steps with parameters: `@ko.step`

For a step that needs the whole frame, or parameters you want validated, write a function from frame to
frame and decorate it. Parameters are a `ko.Params` model (pydantic), so wrong values fail when the step
is configured, not halfway through a batch:

```python
from typing import Annotated

from pydantic import Field


class Darken(ko.Params):
    factor: Annotated[float, Field(gt=0, le=1)] = 0.5


@ko.step(params=Darken, flag="darken", reads=["image"], writes=["image"])
def darken(frame: ko.Frame, p: Darken) -> ko.Frame:
    return frame.replace(image=(frame.image * p.factor).astype(frame.image.dtype))


darker = ko.run(darken.configure(factor=0.3), frame)
```

Without `params`, the function takes only the frame (`@ko.step` with no arguments works too).

## Wiring: `reads`, `writes` and `ko.check`

`ko.apply` steps know what they read and write. `@ko.step` steps say it with `reads=` and `writes=`; a step
that does not declare them is treated as reading and writing anything. `ko.check(node, frame)` follows the
fields through the whole pipeline, including machines and parallel blocks, and raises `ko.errors.WiringError`
listing every step that reads a field no earlier step wrote:

```python
broken = ko.Pipeline.linear(
    [ko.apply(ops.threshold.otsu).on("extras.gray", into="mask")],  # nobody wrote extras.gray
    name="broken",
)

try:
    ko.check(broken, frame)
except ko.errors.WiringError as error:
    print(error)
```

`ko.wiring.problems(node, frame)` returns the same list without raising.

## When a step fails

An exception inside a step is re-raised as `ko.errors.StepError`, with the step's path in the pipeline and a
description of the frame it received:

```python
failing = ko.Pipeline.linear([ko.apply(ops.filters.median, size=-4)], name="failing")

try:
    ko.run(failing, frame)
except ko.errors.StepError as error:
    print(error.path)  # ('failing', 'median')
```
