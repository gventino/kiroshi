# kiroshi

Opinionated, typed image processing on top of OpenCV, NumPy and matplotlib.

Everything you would do by gluing `cv2`, `numpy` and `matplotlib.pyplot` together, behind one unified API with fixed conventions (RGB, boolean masks, `(x, y)` coordinates), full type hints and pydantic-validated parameters. Pipelines are state machines whose steps can be switched on and off with feature flags, nested, run in parallel, traced and turned into experiments.

```python
import kiroshi as ko
```

> Status: early design. See [DESIGN.md](DESIGN.md) for the plan.

## Development

Requires [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/).

```bash
uv sync --all-extras   # creates .venv with Python 3.15 and every optional dependency
just check             # format, lint, types (pyright strict), complexity and tests
just fmt               # format and autofix
```
