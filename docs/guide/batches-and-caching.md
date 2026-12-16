# Batches and caching

```python
import kiroshi as ko
from kiroshi import ops

segment = ko.Pipeline.linear(
    [
        ko.apply(ops.color.channel, name=ops.color.Channel.SATURATION).on("image", into="extras.s"),
        ko.apply(ops.filters.gaussian, sigma=2).on("extras.s").with_flag("smooth"),
        ko.apply(ops.threshold.otsu).on("extras.s", into="mask"),
        ko.apply(ops.regions.fill_holes).on("mask"),
    ],
    name="segment",
)
```

## Datasets

A dataset is anything you can iterate over that yields `ko.Sample`s (an id and a frame) and has a length:

| Dataset | Gives |
| --- | --- |
| `ko.ImageFolder(folder, pattern="*")` | Every image in a folder, read lazily, ids from the file names |
| `ko.PairedFolder(images, masks, suffix=...)` | Images with their ground-truth masks in `reference` |
| `ko.Samples([...])` | Samples you already have in memory |
| `ko.tables.samples(table, image=..., reference=...)` | Samples from a DataFrame of paths, after filtering it |

```python
samples = ko.PairedFolder("images/", "masks/", suffix="_segmentation.png")
print(len(samples), ko.tables.of_dataset(samples).head())
```

## Running a batch

`ko.run_batch` runs a node on every sample and returns the output samples, in order:

```python
results = ko.run_batch(segment, samples, executor=ko.exec.Thread(), progress=True)
table = ko.tables.of_results(results)  # one row per sample
```

| Executor | Runs samples | Good for |
| --- | --- | --- |
| `ko.exec.Serial()` (default) | One after another | Debugging, small sets |
| `ko.exec.Thread(workers)` | In threads | OpenCV-heavy pipelines (OpenCV releases the GIL) |
| `ko.exec.Process(workers)` | In worker processes | Pure-Python or NumPy-heavy steps |

`progress=True` prints a progress line with the time left. The same executors run the branches of
`ko.Parallel` blocks when passed to `ko.run`.

`backend="cupy"` runs every sample on the GPU (see [GPU](gpu.md)); without it, the batch uses the backend of
the enclosing `ko.context`. The backend is passed to each task explicitly, like flags and the cache, so it
also reaches worker processes. Each sample moves to the GPU and back on its own: batches are not stacked into
one array yet.

```python
backend = "cupy" if "cupy" in ko.backend.available() else "numpy"
on_backend = ko.run_batch(segment, samples, backend=backend, executor=ko.exec.Thread())
assert all(result.frame.backend == "numpy" for result in on_backend)
```

!!! warning "Worker processes import your script"

    `ko.exec.Process` starts workers with `forkserver` (Linux, macOS) or `spawn` (Windows), which import the
    main script again. Put the work under `if __name__ == "__main__":`, and define your own steps at module
    level (not inside functions), so the workers can find them. `ko.exec.START_METHOD` says which one is used.
    With the GPU backend, every worker opens its own CUDA context, which takes time and GPU memory: threads
    are usually the better executor there.

```python
if __name__ == "__main__":
    results = ko.run_batch(segment, samples, executor=ko.exec.Process(workers=2))
```

## Caching

With a cache, a step that already ran on the same input with the same parameters is not run again. Keys
chain through the pipeline: the key of a step's output depends on its input's key and on the step's own
fingerprint (its function's code, its parameters and the values the function captures), so changing one
step re-runs it and everything after it, and nothing before.

```python
memory = ko.MemoryCache(max_bytes=500_000_000)
first = ko.run_batch(segment, samples, cache=memory)
again = ko.run_batch(ko.configure(segment, "otsu", above=True), samples, cache=memory)  # reuses the first steps
print(memory.stats())
```

`ko.DiskCache(folder, max_bytes=...)` keeps results between runs and works with worker processes. Both
have `stats()` and `clear()`; when full, the least recently used entries go first.

The backend is part of the key: results computed on the GPU may differ from the CPU's by one level in a few
pixels, so a run on one backend never reuses the other's results. Keys of runs in host memory are the same as
before the GPU backend existed.

```python
disk = ko.DiskCache(".cache/segment", max_bytes=2_000_000_000)
results = ko.run_batch(segment, samples, cache=disk)
```

## Traces of a batch

`ko.trace_batch` returns one trace per sample, also from worker processes. `ko.tables.step_times` adds them
up: calls, total and mean seconds, and share of the time per step, slowest first:

```python
traces = ko.trace_batch(segment, samples, executor=ko.exec.Thread())
print(ko.tables.step_times(traces))
```
