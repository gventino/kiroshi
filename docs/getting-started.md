# Getting started

## Install

kiroshi needs Python 3.13 or newer. The package is called `kiroshi-optics`; the module is `kiroshi`.

=== "pip"

    ```bash
    pip install "kiroshi-optics[seaborn,stats,yaml,anim]"
    ```

=== "uv"

    ```bash
    uv add "kiroshi-optics[seaborn,stats,yaml,anim]"
    ```

The core needs only NumPy, OpenCV (headless), matplotlib, pydantic and pandas. The extras add:

| Extra | Adds | Used by |
| --- | --- | --- |
| `seaborn` | seaborn | the seaborn plotting backend |
| `stats` | SciPy | Wilcoxon tests in experiments |
| `skimage` | scikit-image | functions you take from scikit-image |
| `yaml` | PyYAML | pipeline specs in YAML (JSON needs nothing) |
| `anim` | imageio | GIF and MP4 animations of traces |

To run pipelines on an NVIDIA GPU, also install the [CuPy](https://cupy.dev) wheel for your CUDA version
(`cupy-cuda12x` or `cupy-cuda13x`). It is not an extra because CuPy publishes one wheel per CUDA version;
the [GPU guide](guide/gpu.md) has the details.

## A first pipeline

A pipeline is a list of steps. `ko.apply` turns any function from `kiroshi.ops` (or your own) into a step;
`.on(...)` says which fields of the frame it reads and `into=` where it writes. Here, a lesion is segmented
by thresholding the saturation channel:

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
result = ko.run(segment, frame)
print(result.describe())
```

`ko.Frame` holds the image and everything computed from it: `mask`, `contour`, `reference` (a ground-truth
mask), named arrays in `extras` and plain values in `meta`. Frames are immutable; every step returns a new
one.

## See every step

`ko.trace` runs the pipeline and keeps each step's input and output. `ko.viz.trail` draws them, showing for
each step the field it wrote:

```python
trace = ko.trace(segment, frame)
ko.viz.save(ko.viz.trail(trace), "trail.png")
```

![The trail of the segmentation pipeline](assets/trail.png)

## Switch steps off

The Gaussian step has a flag, `smooth`. Flags are on unless switched off, for one run or for a block of
code:

```python
rough = ko.run(segment, frame, flags={"smooth": False})

with ko.context(flags=ko.Flags().set(smooth=False)):
    rough = ko.run(segment, frame)
```

## Check before running

`ko.check` follows what each step reads and writes and fails, before anything runs, if a step reads a
field nobody wrote. A pipeline can also be drawn as a [Mermaid](https://mermaid.js.org) diagram:

```python
ko.check(segment, frame)
print(ko.to_mermaid(segment))
```

```mermaid
--8<-- "docs/assets/segment.mmd"
```

## Next

The [guide](guide/frames-and-steps.md) goes through each piece in turn: frames and steps, composition,
flags and tracing, batches, experiments, specs, and plots and tables. The [demos](demos.md) are complete
programs.

!!! note "Scripts that use worker processes"

    With `ko.exec.Process`, put the script's work under `if __name__ == "__main__":`. Worker processes
    import the script again, and without the guard they would start the work again too.
