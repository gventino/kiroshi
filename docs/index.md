---
hide:
  - navigation
---

<p align="center">
  <img alt="kiroshi" src="assets/logo.png" width="380">
</p>

<p align="center">
  <b>Opinionated, typed image processing on top of OpenCV, NumPy, matplotlib and pandas.</b><br>
  Pipelines as state machines, feature flags, parallel blocks, tracing, caching and experiments.
</p>

Everything you would do by gluing `cv2`, `numpy`, `matplotlib` and `pandas` together, behind one API with
fixed conventions (RGB images, boolean masks, `(x, y)` coordinates), full type hints and pydantic-validated
parameters.

```bash
pip install "kiroshi-optics[seaborn,stats,yaml,anim]"
```

```python
import kiroshi as ko
from kiroshi import ops

segment = ko.Pipeline.linear(
    [
        ko.apply(ops.color.channel, name=ops.color.Channel.SATURATION).on("image", into="extras.s"),
        ko.apply(ops.filters.gaussian, sigma=2).on("extras.s").with_flag("smooth"),
        ko.apply(ops.threshold.otsu).on("extras.s", into="mask"),
        ko.apply(ops.regions.fill_holes).on("mask"),
        ko.apply(ops.contour.find).on("mask", into="contour"),
    ],
    name="segment",
)

frame = ko.Frame(image=ko.io.read("lesion.jpg"))
result = ko.run(segment, frame, flags={"smooth": False})  # switch a step off without touching code
```

## Why kiroshi

<div class="grid cards" markdown>

-   **Pipelines you can see**

    ---

    Steps compose into linear pipelines, guarded state machines and parallel blocks, all nestable.
    `ko.trace` records every step's input and output, and `ko.viz.trail` draws them in one figure.

    [Composition →](guide/composition.md)

-   **Experiments without glue code**

    ---

    Feature flags switch steps on and off by name. Ablations, grids and sensitivity studies run over a
    dataset in parallel, with bootstrap intervals, Wilcoxon tests and Holm correction.

    [Experiments →](guide/experiments.md)

-   **Mistakes caught early**

    ---

    Parameters are validated by pydantic, frames are read-only, `ko.check` verifies the wiring before
    anything runs, and a failing step says where it was and what it received.

    [Frames and steps →](guide/frames-and-steps.md)

-   **From notebook to batch**

    ---

    The same pipeline runs on one image, on a folder with worker processes and a disk cache, or from a
    YAML file.

    [Batches and caching →](guide/batches-and-caching.md)

-   **On the GPU when it pays off**

    ---

    `backend="cupy"` keeps a run on an NVIDIA GPU with the same steps; operations without a GPU version fall
    back to the CPU visibly, and `ko.profile` measures each step on both before you choose.

    [GPU →](guide/gpu.md)

</div>

## Where to go next

| If you want to | Read |
| --- | --- |
| Install it and run a first pipeline | [Getting started](getting-started.md) |
| Learn the pieces one by one | The [guide](guide/frames-and-steps.md), in order |
| See complete programs | The [demos](demos.md), from a synthetic tour to the PDI skin lesion pipeline |
| Run a pipeline on a GPU, and know whether it is worth it | The [GPU guide](guide/gpu.md) |
| Look up a function | The [API reference](reference/kiroshi/index.md) |
| Know why it is built this way | The [design](design.md) |
