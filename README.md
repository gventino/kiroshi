# kiroshi

Opinionated, typed image processing on top of OpenCV, NumPy and matplotlib.

Everything you would do by gluing `cv2`, `numpy` and `matplotlib.pyplot` together, behind one unified API with fixed conventions (RGB, boolean masks, `(x, y)` coordinates), full type hints and pydantic-validated parameters. Pipelines are state machines whose steps can be switched on and off with feature flags, nested, run in parallel, traced and turned into experiments.

```python
import kiroshi as ko
```

> Status: the core (frames, steps, state machines, parallel branches, feature flags, tracing) works.
> The `ops`, `io`, `metrics` and `viz` layers come next. See [DESIGN.md](DESIGN.md) for the plan.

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

## Development

Requires [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/).

```bash
uv sync --all-extras   # creates .venv with Python 3.15 and every optional dependency
just check             # format, lint, types (pyright strict), complexity and tests
just fmt               # format and autofix
```
