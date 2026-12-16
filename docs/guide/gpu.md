# GPU

A run can keep its frames on an NVIDIA GPU instead of in host memory. Nothing in a pipeline changes:
the same steps and the same `ops` calls run on CuPy arrays, the frame moves to the GPU once at the start of
the run, and the result comes back to the host once at the end.

## Installing

The GPU backend uses [CuPy](https://cupy.dev). Install the wheel that matches your CUDA version next to
kiroshi (CuPy publishes one per CUDA major version, so kiroshi does not pick one for you):

```bash
pip install kiroshi-optics cupy-cuda12x   # or cupy-cuda13x
```

`ko.backend.available()` lists the backends that can run on this machine: `numpy` always, `cupy` when CuPy
is installed and a CUDA device is present.

## Running on the GPU

Pass `backend=` to `ko.run`, `ko.trace`, `ko.run_batch`, `ko.trace_batch` or `Experiment.run`, or set it
for a whole block with `ko.context(backend=...)`. Asking for a backend that cannot run raises
`BackendUnavailableError` right away, before any step runs.

```python
import kiroshi as ko
from kiroshi import ops

segment = ko.Pipeline.linear(
    [
        ko.apply(ops.color.channel, name=ops.color.Channel.SATURATION).on("image", into="extras.s"),
        ko.apply(ops.filters.gaussian, sigma=4).on("extras.s"),
        ko.apply(ops.threshold.otsu).on("extras.s", into="mask"),
        ko.apply(ops.morph.opening, size=5).on("mask"),
        ko.apply(ops.regions.fill_holes).on("mask"),
        ko.apply(ops.regions.largest).on("mask"),
        ko.apply(ops.contour.find).on("mask", into="contour"),
    ],
    name="segment",
)
frame = ko.Frame(image=ko.io.read("lesion.jpg"))

backend = "cupy" if "cupy" in ko.backend.available() else "numpy"
result = ko.run(segment, frame, backend=backend)
assert result.backend == "numpy"
print(backend, result.mask.sum())
```

The result is always back in host memory, so metrics, tables, `ko.io` and `ko.viz` work as before. Frames
inside a trace stay where they were computed; `ko.viz` copies them to the host before drawing, and
`frame.to("numpy")` (or `frame.to("cupy")`) moves every array of a frame explicitly.

## Choosing a backend: measure it

kiroshi never switches between the CPU and the GPU on its own. Whether a step is faster on the GPU depends
on the operation, on the image size and, above all, on whether its neighbours also run there: an operation
that has to go back to the CPU copies the frame twice, and on a typical PCIe link that costs more than most
filters. A threshold per operation cannot see that, so the choice is made per pipeline, with numbers:

```python
table = ko.profile(segment, frame, repeat=3)
print(table.round(2))
```

`ko.profile` runs the pipeline on every available backend (after a warm-up run) and returns one row per
step with its median time, the number of operations that fell back to the CPU, and the speedup over the
first backend. The last row is the whole run, including the copies to the GPU and back.

## What runs on the GPU

Operations with a GPU implementation give OpenCV's result: exactly, or within one level on `uint8` filters
where OpenCV uses fixed-point arithmetic (and within float rounding on `float32`).

| Module | On the GPU |
| --- | --- |
| `color` | `to_gray`; `channel` for red, green, blue, saturation and value |
| `filters` | `gaussian` (sigma > 0), `box`, `sharpen` |
| `morph` | every operation (`morphology` and its shortcuts), odd sizes |
| `threshold` | `fixed`, `otsu`, `otsu_value` |
| `regions` | `components` (OpenCV's label order), `fill_holes`, `largest`, `remove_small`, `central`, `touching_border` |
| `edges` | `sobel` and `magnitude` (3x3), `scharr` |
| `frequency` | every function |
| `geometry`, `draw`, `ko.array` | `crop`, `flip`, `draw.canvas`, the dtype helpers |

Everything else (contours, features, histograms, inpainting, the median filter, which is slower in CuPy than
in OpenCV, ...) runs on the CPU when given GPU arrays. Each such fallback issues a `HostFallbackWarning`
naming the operation, and is recorded in the trace: `event.transfers` on each step, `trace.transfers()` for
the whole run, and a `transfers` column in `ko.tables.of_trace`.

```python
recorded = ko.trace(segment, frame, backend=backend)
print([transfer.operation for transfer in recorded.transfers()])
print(ko.tables.of_trace(recorded)[["path", "seconds", "transfers"]])
```

To silence the warnings once you know a pipeline's fallbacks, filter the category:

```python
import warnings

warnings.simplefilter("ignore", ko.errors.HostFallbackWarning)
```

## Caching and reproducibility

Results computed on the GPU can differ from the CPU's by one level in a few pixels, so the cache never
mixes them: the backend is part of every cache key. Arrays on the GPU cannot be made read-only; the frames a
run returns are back on the host and read-only as usual.

## Your own operations

Steps written with `ops` run on the GPU as they are. Code that uses NumPy directly runs on any backend if it
takes its array module from the data, with `ko.backend.xp_of(array)`. An operation of your own that calls
OpenCV can join the dispatch: decorate it with `ko.backend.device_aware`, and register a GPU version with
`ko.backend.implements` (it receives the same arguments, already on the GPU, and may return
`NotImplemented` to fall back to the CPU for arguments it does not handle):

```python
import cv2
import numpy as np


@ko.backend.device_aware
def emphasize(gray: np.ndarray, amount: float = 1.0) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (0, 0), 2)
    return np.asarray(cv2.addWeighted(gray, 1 + amount, blurred, -amount, 0))


@ko.backend.implements(emphasize)
def emphasize_on_gpu(gray, amount=1.0):
    if gray.dtype != np.float32:
        return NotImplemented
    return gray * (1 + amount) - ops.filters.gaussian(gray, 2) * amount


gray = ko.array.to_float(ops.color.to_gray(frame.image))
print(emphasize(gray).shape, ko.backend.implemented(emphasize))
```

Another array library can be added as a backend with `ko.backend.register(name, module, factory)`, where
`factory` builds an object with the `ko.backend.Backend` protocol (`xp`, `to_device`, `to_host`,
`synchronize`).
