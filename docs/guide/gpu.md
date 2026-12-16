# GPU

A run can keep its frames on an NVIDIA GPU instead of in host memory. Nothing in a pipeline changes:
the same steps and the same `ops` calls run on CuPy arrays, the frame moves to the GPU once at the start of
the run, and the result comes back to the host once at the end.

## Installing

The GPU backend uses [CuPy](https://cupy.dev). Install the wheel that matches your CUDA version next to
kiroshi (CuPy publishes one per CUDA major version, so kiroshi does not pick one for you):

```bash
pip install kiroshi-optics cupy-cuda12x
```

(`cupy-cuda13x` for CUDA 13.)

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

The result is always back in host memory, arrays inside `meta` values included, so metrics, tables, `ko.io`
and `ko.viz` work as before. Frames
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

## Where it pays off, and where it does not

Measured with `just bench` (see `bench/README.md`) on an RTX 3060 against an i5-12400 with 12 threads,
synthetic lesion images. Speedups are against the CPU; "with copies" includes moving the input to the GPU
and the result back.

**A whole pipeline** (saturation, gaussian sigma 8, Otsu, fill holes, largest component) gains with the image
size, and loses most of it as soon as some of its steps run on the CPU:

| Image | CPU | GPU | GPU with copies | GPU, fill holes and largest on the CPU |
| --- | --- | --- | --- | --- |
| 0.25 MP | 3.1 ms | 0.60x | 0.54x | 1.09x |
| 1 MP | 11.9 ms | 1.98x | 1.88x | 1.17x |
| 6 MP | 68.0 ms | 3.57x | 3.07x | 1.01x |
| 12 MP | 127.4 ms | 3.86x | 3.13x | 0.98x |
| 32 images of 1 MP | 185.7 ms (12 threads) | 0.85x, image by image | - | - |

**Where it shines** (12 MP; operations whose speedup survives the copies are the ones worth running alone):

| Operation | CPU | GPU | GPU with copies |
| --- | --- | --- | --- |
| FFT low-pass (`float32`) | 1393 ms | 40.0x | 21.9x |
| Sobel and Scharr (`float32`) | 15 to 42 ms | 10 to 12x | 0.6 to 1.9x |
| Otsu (`uint8`) | 15.2 ms | 9.3x | 2.4x |
| fill holes (mask) | 31.7 ms | 7.8x | 3.3x |
| saturation channel (`uint8`) | 11.8 ms | 4.6x | 1.2x |
| gaussian, sigma 2 (`float32`) | 15.4 ms | 4.0x | 0.74x |
| largest / central component (mask) | 58 to 64 ms | 3.7 to 3.9x | 2.8 to 3.2x |
| opening 15x15 (mask) | 28.0 ms | 3.3x | 2.1x |

**Where it does not:**

| Case | GPU against CPU | Why |
| --- | --- | --- |
| Small images (0.25 MP): Otsu, labelling, fill holes, region selection | 0.3x to 0.45x | each operation is a few kernel launches and a wait; the CPU is done first |
| `to_gray` at any size | 0.45x to 0.96x | OpenCV's SIMD conversion is already memory-bound; it is on the GPU only to avoid copies |
| `sharpen` | about 1x | same; kept to avoid copies |
| One cheap filter with copies (gaussian, Scharr) | 0.5x to 0.75x | the copies cost more than the filter |
| Median filter, bilateral, non-local means, Canny, contours | about 1x on the device data, 0.4x to 0.8x with copies | no GPU version: they run on the CPU (OpenCV's OpenCL path is 3x to 9x faster for these, a possible future backend) |
| A batch, image by image | 0.85x against 12 CPU threads | small launches per image; stacking the batch into one kernel gives 2.4x (not in kiroshi yet) |

The same pipeline that wins 3.9x at 12 MP loses at 0.25 MP, and gives back its whole gain when two of its
steps fall back. That is why kiroshi leaves the choice to you, with `ko.profile` to make it.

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
the whole run, and a `transfers` column in `ko.tables.of_trace`. Like `seconds`, a pipeline's row in that
column includes the fallbacks of its steps, so add up the rows of plain steps (`step` is `True`) to count
the fallbacks of a run.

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

## Memory, threads and processes

- **GPU memory.** A run holds the frames of the steps it is between on the GPU; a trace holds every step's
  output there until it is dropped, so tracing large images on a small GPU can run out of memory. CuPy keeps
  freed memory in a pool for reuse: `cupy.get_default_memory_pool().free_all_blocks()` gives it back.
- **Threads** (`ko.exec.Thread`) share the GPU and its memory pool, and are the executor to use with it.
  CuPy runs each thread on its own default stream.
- **Processes** (`ko.exec.Process`) each open their own CUDA context (time and memory per worker), and on
  Windows they start with `spawn`, so the main script must be guarded by `if __name__ == "__main__":`.
- **One GPU.** Runs use CuPy's current device; to use another one, select it with `cupy.cuda.Device(n)`
  around the run.

## Helpers

| Function | Does |
| --- | --- |
| `ko.backend.available()` | Names of the backends that can run here |
| `ko.backend.get(name)` | The backend object (`xp`, `to_device`, `to_host`, `synchronize`) |
| `ko.backend.move(value, name)` | `value` with every array inside it (also in tuples, lists, dicts, dataclasses) on `name` |
| `ko.backend.to_host(value)` | The same, to NumPy |
| `ko.backend.name_of(array)`, `of(array)` | The backend an array belongs to |
| `ko.backend.xp_of(array)` | Its NumPy-like module (`numpy` or `cupy`) |
| `ko.backend.recording()` | A block that collects the CPU fallbacks made inside it |
| `ko.backend.implemented(op, on="cupy")` | Whether an operation has a version on that backend |

```python
on_backend = ko.backend.move({"image": frame.image, "size": 3}, backend)
xp = ko.backend.xp_of(on_backend["image"])
with ko.backend.recording() as fallbacks:
    ops.contour.find(ko.backend.move(result.mask, backend))
print(xp.__name__, [transfer.operation for transfer in fallbacks])
```

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `BackendUnavailableError: the cupy backend needs CuPy` | Install the CuPy wheel for your CUDA version (`nvidia-smi` shows it) |
| `BackendUnavailableError: ... no CUDA device is available` | CuPy is installed but sees no GPU: driver, `CUDA_VISIBLE_DEVICES`, or a machine without one |
| `HostFallbackWarning` on a step | That operation has no GPU version (or not for these arguments); see the table above and the trace's `transfers` |
| The GPU run is slower than the CPU | Small images or fallbacks between GPU steps: check `ko.profile`, and stay on the CPU if the table says so |
| A step's result differs by one level from the CPU | Expected for `uint8` filters (OpenCV computes them in fixed point); everything else is exact or within float rounding |
| The first GPU run is slow | CuPy compiles its kernels on first use and caches them on disk; later runs (and `ko.profile`, which warms up) do not pay it |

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
