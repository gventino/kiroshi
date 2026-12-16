<h1 align="center">kiroshi</h1>

<p align="center">
  <img alt="Python 3.13+" src="https://img.shields.io/badge/python-3.13%2B-3776AB?logo=python&logoColor=white">
  <img alt="uv" src="https://img.shields.io/badge/managed%20with-uv-DE5FE9?logo=uv&logoColor=white">
  <img alt="pyright strict" src="https://img.shields.io/badge/pyright-strict-1F6FEB">
  <img alt="ruff" src="https://img.shields.io/badge/lint-ruff-D7FF64?logo=ruff&logoColor=black">
  <img alt="complexity A" src="https://img.shields.io/badge/complexity-A-2EA44F">
  <img alt="local CI" src="https://img.shields.io/badge/CI-just%20check-8250DF">
  <img alt="MIT license" src="https://img.shields.io/badge/license-MIT-blue">
  <a href="https://kiroshi.gventino.com/"><img alt="docs" src="https://img.shields.io/badge/docs-kiroshi.gventino.com-526CFE"></a>
</p>

<p align="center">
  <img alt="kiroshi" src="https://raw.githubusercontent.com/gventino/kiroshi/master/docs/assets/logo.png" width="420">
</p>

<p align="center">
  <b>Opinionated, typed image processing on top of OpenCV, NumPy, matplotlib and pandas.</b><br>
  Pipelines as state machines, feature flags, parallel blocks, tracing, caching and experiments.
</p>

---

```python
import kiroshi as ko
```

Everything you would do by gluing `cv2`, `numpy`, `matplotlib` and `pandas` together, behind one API with
fixed conventions (RGB images, boolean masks, `(x, y)` coordinates), full type hints and pydantic-validated
parameters.

## Contents

- [Quick start](#quick-start)
- [Concepts](#concepts)
- [A tour](#a-tour)
- [Demos and docs](#demos-and-docs)
- [Development](#development)
- [License](#license)

## Quick start

```bash
pip install "kiroshi-optics[seaborn,stats,yaml,anim]"
# or
uv add "kiroshi-optics[seaborn,stats,yaml,anim]"
```

The package is `kiroshi-optics`; the module is `kiroshi`. The extras are optional: `seaborn` (plot backend), `stats` (Wilcoxon and bootstrap), `skimage`, `yaml`
(pipeline specs) and `anim` (GIF/MP4 animations). For the GPU backend, also install the CuPy wheel for your
CUDA version (`cupy-cuda12x` or `cupy-cuda13x`); see the [GPU guide](https://kiroshi.gventino.com/guide/gpu/).

```python
import kiroshi as ko
from kiroshi import ops

segment = ko.Pipeline.linear(
    [
        ko.apply(ops.color.channel, name=ops.color.Channel.SATURATION).on("image", into="extras.s"),
        ko.apply(ops.filters.gaussian, sigma=8).on("extras.s").with_flag("smooth"),
        ko.apply(ops.threshold.otsu).on("extras.s", into="mask"),
        ko.apply(ops.regions.fill_holes).on("mask"),
        ko.apply(ops.contour.find).on("mask", into="contour"),
    ],
    name="segment",
)

frame = ko.Frame(image=ko.io.read("lesion.jpg"))
result = ko.run(segment, frame, flags={"smooth": False})  # switch a step off without touching code
ko.viz.trail(ko.trace(segment, frame))  # every step's output in one figure
```

## Concepts

| Concept | What it is |
| --- | --- |
| `ko.Frame` | Immutable, read-only state passed between steps: `image`, `mask`, `contour`, `reference`, plus `extras` (arrays) and `meta` (values). |
| `ko.ops` | Typed pure functions by task: `color`, `filters`, `morph`, `threshold`, `regions`, `contour`, `geometry`, `edges`, `features`, `transforms`, `frequency`, `histogram`, `draw`, `inpaint`. |
| `ko.apply` / `@ko.step` | Turn an `ops` function (or your own) into a step; `@ko.step(params=P)` adds pydantic-validated parameters. |
| `ko.Pipeline` / `ko.Machine` | Linear pipelines and state machines with guarded transitions. Both nest. |
| `ko.Parallel` | Branches that read the same frame, merged `strict`, `last_wins` or `namespaced`. |
| `ko.Flags` | Switch any step or block on and off by name, also from the environment. |
| `ko.trace` | Every step's input, output and duration, for figures, GIFs and timing tables. |
| `ko.check` | Verifies before running that every step's inputs are written by an earlier step. |
| `ko.run_batch` | Many samples with `Serial`, `Thread` or `Process` executors, a memory or disk cache and a progress line. |
| `ko.Experiment` | Ablation, grid, sensitivity and product variants, with bootstrap CIs, Wilcoxon and Holm. |
| `ko.tables` | Results, traces, datasets and flags as pandas DataFrames. |
| `ko.PipelineSpec` / `ko.MachineSpec` | Pipelines and machines as YAML or JSON. |
| `ko.backend` / `ko.profile` | Run a pipeline on an NVIDIA GPU with `backend="cupy"`, and measure per step whether it pays off. |

## A tour

**Your own steps**, with validated parameters and declared fields:

```python
from typing import Annotated
from pydantic import Field


class Scale(ko.Params):
    factor: Annotated[float, Field(gt=0)] = 2.0


@ko.step(params=Scale, flag="scale", reads=["image"], writes=["image"])
def scale(frame: ko.Frame, p: Scale) -> ko.Frame:
    return frame.replace(image=frame.image * p.factor)


pipeline = ko.Pipeline.linear([scale.configure(factor=3), segment], name="demo")
print(ko.to_mermaid(pipeline))  # the pipeline as a diagram
```

**Parallel blocks**: branches read the same frame and their results are merged:

```python
edges = ko.Pipeline.linear(
    [
        ko.apply(ops.color.to_gray).on("image", into="extras.gray"),
        ko.Parallel(
            {
                "loose": ko.apply(ops.edges.canny, low=20, high=60).on("extras.gray", into="extras.edges"),
                "tight": ko.apply(ops.edges.canny, low=100, high=200).on("extras.gray", into="extras.edges"),
            },
            merge=ko.merge.namespaced,  # extras.loose.edges and extras.tight.edges
        ),
    ],
    name="edges",
)
```

**Batches and experiments**:

```python
samples = list(ko.PairedFolder("images/", "masks/", suffix="_segmentation.png"))
results = ko.run_batch(segment, samples, executor=ko.exec.Process(), cache=ko.DiskCache(".cache"), progress=True)
ko.tables.of_results(results)  # one row per image

table = ko.Experiment(segment, ko.experiments.ablation(segment)).run(samples, progress=True)
table.summary("dice")  # mean, median and bootstrap CI per variant
table.against("full")  # paired differences with Holm-adjusted p-values
```

**On a GPU**, with the same steps, after measuring whether it pays off for this pipeline and image size:

```python
print(ko.profile(segment, frame))
result = ko.run(segment, frame, backend="cupy")
```

> With `ko.exec.Process`, scripts need the usual `if __name__ == "__main__":` guard: worker processes
> import the script again.

**Specs**: a pipeline can be saved and built back:

```python
ko.spec_of(segment).save("segment.yaml")
same = ko.PipelineSpec.load("segment.yaml").build()
```

## Demos and docs

The [demos](https://github.com/gventino/kiroshi/blob/master/demo/README.md) are complete, commented scripts. Together they use every major feature, and
they double as tutorials ([the documentation](https://kiroshi.gventino.com/demos/) gives a reading order):

| Demo | Shows |
| --- | --- |
| [`classic_vision.py`](https://github.com/gventino/kiroshi/blob/master/demo/classic_vision.py) | An `ops` tour on synthetic images, a `namespaced` parallel block, and mistakes caught by `ko.check`, `StepError` and read-only frames |
| [`segment_lesions.py`](https://github.com/gventino/kiroshi/blob/master/demo/segment_lesions.py) | The PDI skin lesion pipeline, pixel-identical to the original, with flags, traces, a YAML spec and an ablation |
| [`lesion_features.py`](https://github.com/gventino/kiroshi/blob/master/demo/lesion_features.py) | ABCD features in a `strict` parallel block |
| [`adaptive_segmentation.py`](https://github.com/gventino/kiroshi/blob/master/demo/adaptive_segmentation.py) | A guarded `ko.Machine` built from YAML with registered guards |
| [`parameter_study.py`](https://github.com/gventino/kiroshi/blob/master/demo/parameter_study.py) | 28 variants in worker processes, statistics and a heatmap |
| [`video_tracking.py`](https://github.com/gventino/kiroshi/blob/master/demo/video_tracking.py) | Video in and out, a disk cache and step timings from worker processes |

The documentation is at [kiroshi.gventino.com](https://kiroshi.gventino.com/): a getting-started page, a guide to
each part, the demos and the API reference. The design and the reasons behind it are in
[DESIGN.md](https://github.com/gventino/kiroshi/blob/master/DESIGN.md). Pipelines also run on an NVIDIA GPU with CuPy; the
[GPU guide](https://kiroshi.gventino.com/guide/gpu/) shows when that pays off.

## Development

Requires Python 3.13 or newer, [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/). The
project's own environment uses Python 3.15.

```bash
uv sync --all-extras   # .venv with every optional dependency
just check             # the whole CI, locally
just fmt               # format and autofix
just docs-serve        # the documentation, with live reload
```

There is no hosted CI: `just check` is the CI and runs before every commit. Contributions are welcome; see
[CONTRIBUTING.md](https://github.com/gventino/kiroshi/blob/master/CONTRIBUTING.md).

| Step | Tool |
| --- | --- |
| Format and lint | ruff |
| Types | pyright, strict mode |
| Complexity | xenon, every block rated A |
| Tests | pytest and hypothesis on Python 3.15, then on 3.13 and 3.14 (each in its own `.venv-3.x`) |
| Lowest versions | The tests on Python 3.13 with the oldest dependency versions allowed |
| Smoke runs | The two demos that make their own data |
| Package | `twine check` on the wheel and sdist, then the wheel installed in a clean environment and a demo run |
| Docs | Zensical build in strict mode; every Python example in the docs runs as a test |

Releases go through `just release X.Y.Z` (TestPyPI, then PyPI); see
[RELEASING.md](https://github.com/gventino/kiroshi/blob/master/RELEASING.md).

Releases are listed in the [changelog](https://github.com/gventino/kiroshi/blob/master/CHANGELOG.md).

## License

[MIT](https://github.com/gventino/kiroshi/blob/master/LICENSE).
