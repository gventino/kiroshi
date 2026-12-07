# kiroshi

Opinionated, typed image processing on top of OpenCV, NumPy and matplotlib.

Everything you would do by gluing `cv2`, `numpy` and `matplotlib.pyplot` together, behind one unified API with fixed conventions (RGB, boolean masks, `(x, y)` coordinates), full type hints and pydantic-validated parameters. Pipelines are state machines whose steps can be switched on and off with feature flags, nested, run in parallel, traced and turned into experiments.

```python
import kiroshi as ko
```

> Status: core (frames, steps, state machines, parallel branches, feature flags, tracing), `ops`, `io`,
> `metrics`, `viz`, batch execution, caching, experiments and YAML specs work. GPU support is planned but not
> implemented (see section 10 of [DESIGN.md](DESIGN.md)).

```python
import numpy as np
from typing import Annotated
from pydantic import Field

import kiroshi as ko


class Scale(ko.Params):
    factor: Annotated[float, Field(gt=0)] = 2.0


@ko.step(params=Scale, flag="scale")
def scale(frame: ko.Frame, p: Scale) -> ko.Frame:
    return frame.replace(image=frame.image * p.factor)


@ko.step
def threshold(frame: ko.Frame) -> ko.Frame:
    return frame.replace(mask=frame.image.mean(axis=-1) > 0.5)


pipeline = ko.Pipeline.linear([scale.configure(factor=3), threshold], name="demo")
frame = ko.Frame(image=np.random.default_rng(0).random((64, 64, 3)))

result = ko.run(pipeline, frame, flags={"scale": False})  # skip a step without touching code
trace = ko.trace(pipeline, frame)  # every step's output and duration
print(ko.to_mermaid(pipeline))
```

Every OpenCV-style operation lives in `ko.ops` as a typed pure function and becomes a step with `ko.apply`:

```python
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
ko.viz.trail(ko.trace(segment, frame))  # every step's output in one figure
ko.viz.animate(ko.trace(segment, frame), "segment.gif")  # or as a GIF
```

## Development

Requires [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/).

Python 3.13 or newer. The project's own environment uses 3.15.

```bash
uv sync --all-extras   # creates .venv with Python 3.15 and every optional dependency
just check             # the whole CI, locally (below)
just fmt               # format and autofix
just docs              # API reference in site/ (pdoc)
```

There is no hosted CI: `just check` is the CI and runs before every commit. It runs format and lint
(ruff), types (pyright strict), complexity (xenon, every block A), the tests on 3.15 and then on 3.13 and
3.14 (each in its own `.venv-3.x`), the two demos that make their own data, and the docs build.

The [demos](demo/README.md) double as tutorials; [docs/index.md](docs/index.md) says in which order to
read them.
