# kiroshi: design plan

A framework for digital image processing projects. It does not reimplement image operations. It wraps OpenCV, NumPy, scikit-image and matplotlib/seaborn behind one cohesive API and gives the project its structure: pipelines as state machines, steps switched on and off by feature flags, batch and parallel execution, step-by-step tracing and experiments (grid search, ablation, sensitivity).

The motivation comes from a skin lesion segmentation project (the PDI repo). Each part started as loose notebooks and was later reorganized into a state machine, a single context object, experiments as classes and batch evaluation. kiroshi is that organization from day one.

```python
import kiroshi as ko
```

## 1. Goals and non-goals

**Goals**

- Anything you would do by gluing `cv2`, `numpy` and `matplotlib` together should be doable through kiroshi alone: one unified, opinionated and fully typed API, so a project never needs to import the three libraries directly (it still can).
- Write an image processing pipeline as a list of small functions with validated parameters.
- Switch any step on or off through configuration, without touching code, and get ablation studies for free.
- See what each step did (traces, figures, GIFs) without plotting code inside the pipeline.
- Run the same pipeline on one image, on a batch in parallel, or over an experiment grid.
- One operations API on top of OpenCV, NumPy and scikit-image, with fixed conventions (color order, dtypes, masks).
- Pick the plotting backend: matplotlib or seaborn.

**Non-goals (for now)**

- Reimplementing algorithms that OpenCV and scikit-image already provide.
- Distributed orchestration (Prefect, Airflow). The target is one machine with many cores.
- GPU: planned and documented (section 10), not implemented. The design keeps the door open: `ops` are pure array-in/array-out functions and `core` never computes on pixels.
- Neural networks.

## 2. Principles

1. **Functions first.** A step is a function `(Frame, Params) -> Frame` registered with `@ko.step`. No subclassing of a `State` base class.
2. **Composition over inheritance.** Pipelines, machines and parallel branches are all `Node`s and nest freely. Extra behavior (caching, tracing, flags) is added through wrappers and observers, not subclasses.
3. **Protocols over hierarchies.** Contracts are `typing.Protocol`s (`Node`, `Executor`, `Plotter`, `Metric`, `Dataset`). Any object that satisfies the contract works.
4. **Pydantic everywhere.** Parameters, flags, pipeline specs, machines and the `Frame` itself are frozen pydantic models: validated, serializable and comparable, with one uniform API. The `Frame` uses `arbitrary_types_allowed` for its arrays, and its validators only check cheap things (dtype, number of dimensions, matching shapes). Steps build new frames with `Frame.replace(...)`, which goes through `model_copy(update=...)` and therefore skips revalidation in the hot path; `ko.run` validates each step's output only in debug mode.
5. **Immutability.** Every step returns a new `Frame`; nothing is modified in place. That makes tracing and parallelism safe. It is enforced: a frame's arrays are made read-only when the frame is built or returned by a step, so an in-place write raises instead of corrupting a trace or a cache entry.
6. **Fixed conventions.** Images are RGB `uint8` or `float32` in [0, 1]; masks are `bool`; coordinates are `(x, y)`. Conversions to and from OpenCV (BGR, 0/255) happen only at the edges (`io` and `ops`).
7. **Typed arrays.** Public functions take and return typed aliases instead of bare `ndarray`: `ko.Image` (RGB `uint8`/`float32`), `ko.Gray`, `ko.Mask` (`bool`), `ko.Contour` (`float` `(N, 2)` of `(x, y)`), `ko.Points`, `ko.Kernel`. They are `numpy.typing.NDArray` aliases, so they cost nothing at runtime and pyright checks them in strict mode.
8. **Idiomatic Python.** `pathlib`, `functools`, context managers, useful `__repr__`s, no metaclass magic.
9. **Fail early, say where.** Steps may declare the fields they `reads` and `writes`; `ko.check` follows them through pipelines, machines (every path to a state) and parallel blocks, and `run`, `run_batch` and `Experiment.run` call it before running. A step that raises is reported as a `StepError` with its path in the pipeline and a description of its input frame.

## 3. Package layout

```text
src/kiroshi/
├── __init__.py          public API: step, Params, Frame, Pipeline, Machine, Parallel, run, ...
├── core/
│   ├── frame.py         Frame (immutable context: fixed fields + extras)
│   ├── params.py        Params (pydantic base) and Flags
│   ├── step.py          @step, FunctionStep
│   ├── machine.py       Machine, Transition, Pipeline (linear sugar)
│   ├── parallel.py      Parallel (fork/join) and merge policies
│   ├── trace.py         Trace, TraceEvent, Observer
│   └── wiring.py        ko.check: declared reads/writes verified before running
├── ops/                 the cohesive wrapper over the libraries
│   ├── color.py         conversions and channels (rgb, hsv, lab, gray)
│   ├── filters.py       gaussian, median, bilateral
│   ├── morph.py         opening, closing, black-hat, structuring elements
│   ├── threshold.py     Otsu, adaptive, region growing
│   ├── regions.py       connected components, hole filling, region selection, border regions, moments, alignment
│   ├── contour.py       extraction, resampling, smoothing (Fourier, gaussian)
│   ├── geometry.py      resize, standardization, crop, pad, flip, rotate, affine and perspective warps
│   ├── edges.py         Canny, Sobel, Scharr, Laplacian
│   ├── histogram.py     histograms, equalization, CLAHE, back projection
│   ├── frequency.py     DFT/FFT, frequency-domain filters
│   ├── transforms.py    distance transform, Hough lines and circles, watershed, template matching
│   ├── features.py      corners, keypoints (ORB, SIFT), descriptor matching, homography
│   ├── draw.py          lines, shapes, text, contours and mask overlays
│   └── inpaint.py       Telea, Navier-Stokes
├── types.py             typed array aliases: Image, Gray, Mask, Contour, Points, Kernel
├── array.py             dtype and range helpers: to_float, to_uint8, normalize, clip, stack
├── io.py                read/write images and video with conversions; ImageFolder, PairedFolder
├── metrics.py           Dice, Jaccard, pixel confusion matrix, HD95
├── exec.py              Executor: Serial, Thread, Process; run and run_batch
├── cache.py             prefix cache (memory and disk, limited by bytes); function fingerprints from code and captured values
├── tables.py            pandas bridge: results, traces, datasets and flags as DataFrames, and back to samples
├── progress.py          progress line for batches and experiments
├── spec.py              PipelineSpec, MachineSpec: pipelines and machines <-> JSON/YAML; register, register_guard, register_merge
├── experiments/
│   ├── variants.py      grid, ablation, sensitivity -> lists of Variant
│   ├── experiment.py    Experiment and ResultTable
│   └── stats.py         bootstrap CI, Wilcoxon, Holm
├── viz/
│   ├── plotter.py       Plotter protocol; MatplotlibPlotter, SeabornPlotter; use()
│   ├── views.py         overlay, image grid, trace trail
│   └── animate.py       Trace -> GIF/MP4
└── backend.py           (planned, section 10) Backend: NumPy, CuPy, OpenCV T-API
```

## 4. Entities

```mermaid
classDiagram
    direction LR

    class Frame {
        <<pydantic, frozen>>
        +image: ndarray
        +mask: ndarray | None
        +contour: ndarray | None
        +reference: ndarray | None
        +extras: Mapping~str, ndarray~
        +meta: Mapping~str, Any~
        +replace(**fields) Frame
        +with_extra(name, array) Frame
        +extra(name) ndarray
    }

    class Params {
        <<pydantic, frozen>>
        +model_dump() dict
        +replace(**changes) Params
    }

    class Node {
        <<Protocol>>
        +name: str
        +flag: str | None
        +__call__(frame) Frame
    }

    class FunctionStep {
        +fn: Callable
        +params: Params
        +configure(**changes) FunctionStep
    }

    class Machine {
        <<pydantic, frozen>>
        +name: str
        +nodes: Mapping~str, Node~
        +transitions: tuple~Transition~
        +initial: str
        +finals: frozenset~str~
        +flag: str | None
        +to_mermaid(deep) str
    }

    class Pipeline {
        <<factory>>
        +linear(nodes, name) Machine
    }

    class Transition {
        <<pydantic, frozen>>
        +source: str
        +target: str
        +guard: Guard | None
    }

    class Guard {
        <<Protocol>>
        +__call__(frame) bool
    }

    class Parallel {
        <<pydantic, frozen>>
        +name: str
        +branches: Mapping~str, Node~
        +merge: Merge = strict
    }

    class Merge {
        <<Protocol>>
        +__call__(frame, results) Frame
    }

    class Flags {
        <<pydantic, frozen>>
        +enabled: Mapping~str, bool~
        +is_on(flag) bool
        +toggle(flag) Flags
    }

    class RunContext {
        +flags: Flags
        +observers: list~Observer~
        +cache: Cache | None
        +executor: Executor
    }

    class Trace {
        +events: list~TraceEvent~
        +flat() list~TraceEvent~
        +tree() TraceEvent
    }

    class TraceEvent {
        +path: tuple~str~
        +frame: Frame
        +seconds: float
        +skipped: bool
        +children: list~TraceEvent~
    }

    class Observer {
        <<Protocol>>
        +on_enter(path, frame)
        +on_exit(path, frame, seconds)
        +on_skip(path, frame)
    }

    class Executor {
        <<Protocol>>
        +map(fn, items) Iterator
    }

    class Cache {
        +key(path, frame, params) str
        +get(key) Frame | None
        +put(key, frame)
    }

    class Dataset {
        <<Protocol>>
        +__iter__() Iterator~Sample~
        +__len__() int
    }

    class Sample {
        <<pydantic, frozen>>
        +id: str
        +frame: Frame
    }

    class Metric {
        <<Protocol>>
        +name: str
        +__call__(pred, ref) float
    }

    class Variant {
        <<pydantic, frozen>>
        +label: str
        +flags: Flags
        +overrides: Mapping~str, Params~
    }

    class Experiment {
        +pipeline: Node
        +variants: list~Variant~
        +metrics: list~Metric~
        +run(dataset) ResultTable
    }

    class ResultTable {
        +df: DataFrame
        +summary() DataFrame
        +compare(a, b) DataFrame
        +save(path)
    }

    class Plotter {
        <<Protocol>>
        +image(ax, array)
        +overlay(ax, image, mask)
        +lines(ax, df, x, y, hue)
        +bars(ax, df, x, y)
    }

    class Backend {
        <<Protocol>>
        +xp: module
        +to_device(array)
        +to_host(array)
    }

    Node <|.. FunctionStep
    Node <|.. Machine
    Node <|.. Parallel
    FunctionStep o-- Params
    Machine o-- Node : contains (nestable)
    Machine o-- Transition
    Transition --> Guard
    Parallel o-- Node : branches
    Parallel --> Merge
    Pipeline ..> Machine : builds
    Node ..> Frame : Frame -> Frame
    RunContext o-- Flags
    RunContext o-- Observer
    RunContext o-- Cache
    RunContext o-- Executor
    Trace ..|> Observer
    Trace o-- TraceEvent
    Dataset o-- Sample
    Sample o-- Frame
    Experiment o-- Node
    Experiment o-- Variant
    Experiment o-- Metric
    Experiment ..> Dataset
    Experiment ..> ResultTable
    Variant o-- Flags
    Executor <|.. SerialExecutor
    Executor <|.. ThreadExecutor
    Executor <|.. ProcessExecutor
    Plotter <|.. MatplotlibPlotter
    Plotter <|.. SeabornPlotter
    Backend <|.. NumpyBackend
    Backend <|.. CupyBackend
```

The realization arrows (`<|..`) are protocols, not inheritance: `FunctionStep`, `Machine` and `Parallel` only need `name`, `flag` and `__call__`. Data and configuration types (`Frame`, `Sample`, `Params`, `Flags`, `Variant`, `Transition`, `Machine`, `Parallel`) are frozen `pydantic.BaseModel`s; behavior comes from protocols and plain functions, not from class hierarchies.

### 4.1. Frame

`Frame` has fixed fields for what almost every image pipeline produces, plus `extras` for anything else:

| Field | Type | Meaning |
| --- | --- | --- |
| `image` | `ndarray` (H, W, 3) RGB or (H, W) | the current image |
| `mask` | `ndarray[bool]` (H, W) or `None` | the current segmentation |
| `contour` | `ndarray[float]` (N, 2) of `(x, y)` or `None` | the current contour |
| `reference` | `ndarray[bool]` (H, W) or `None` | ground truth, if any; steps never change it |
| `extras` | `Mapping[str, ndarray]` | intermediate arrays (channels, hair masks, distance maps...) |
| `meta` | `Mapping[str, Any]` | scalars and small values (thresholds, measures, ids) |

Validators check that `mask` and `reference` are boolean and share the image's height and width. Replacing `mask` drops the old `contour` unless a new one is given, so a stale contour never survives a new mask.

## 5. The API in use

### 5.1. Steps

```python
from typing import Annotated

from pydantic import Field

import kiroshi as ko
from kiroshi import ops


class Smooth(ko.Params):
    sigma: Annotated[float, Field(gt=0)] = 8.0


@ko.step(params=Smooth, flag="smooth_channel")
def smooth_channel(frame: ko.Frame, p: Smooth) -> ko.Frame:
    return frame.with_extra("channel", ops.filters.gaussian(frame.extra("channel"), p.sigma))


@ko.step  # no parameters and no flag: always runs
def otsu(frame: ko.Frame) -> ko.Frame:
    return frame.replace(mask=ops.threshold.otsu(frame.extra("channel")))
```

`@ko.step` returns a `FunctionStep`: calling it with a `Frame` runs the function with the default parameters, and `smooth_channel.configure(sigma=4)` returns another step with new (pydantic-validated) parameters.

### 5.2. Pipelines, sub-pipelines and parallel branches

```python
refine = ko.Pipeline.linear(
    [ops.morph.opening(9), ops.morph.closing(9), ops.regions.fill_holes(), ops.regions.select("central")],
    name="refine",
)

pipeline = ko.Pipeline.linear(
    [
        ops.geometry.standardize(1024),
        remove_hair,  # a step
        ops.color.channel("s"),
        smooth_channel,
        otsu,
        refine,  # a sub-machine used as a step
        ko.Parallel(  # branches over the same Frame, merged at the end
            {"asymmetry": asymmetry, "border": border_irregularity},
        ),  # default merge: fail if two branches write the same field
    ],
    name="segmentation",
)
```

Beyond linear pipelines, a `Machine` is declared in one call and validated on construction:

```python
segment = ko.Machine(
    name="segment",
    nodes={"measure": measure_contrast, "otsu": otsu, "grow": region_growing, "refine": refine},
    transitions=[
        ko.Transition("measure", "grow", when=lambda f: f.meta["contrast"] < 20),
        ko.Transition("measure", "otsu"),
        ko.Transition("otsu", "refine"),
        ko.Transition("grow", "refine"),
    ],
    initial="measure",
    finals={"refine"},
)
```

There is no `add_state`/`add_transition`: to change a machine, build a new one (`segment.model_copy(update=...)` or a helper such as `ko.replace_node(segment, "otsu", other)`).

### 5.3. Running, flags and tracing

```python
frame = ko.io.read("lesion.jpg")

result = pipeline(frame)  # runs everything
result = ko.run(pipeline, frame, flags={"smooth_channel": False})

trace = ko.trace(pipeline, frame)  # transparent tracing
for event in trace.flat():  # includes the steps inside "refine"
    print(" / ".join(event.path), f"{event.seconds:.3f}s")

ko.viz.use("seaborn")  # or "matplotlib"
ko.viz.trail(trace, fields=["mask"])  # step-by-step figure
ko.viz.animate(trace, "pipeline.gif")
```

A disabled step becomes the identity and shows up in the trace with `skipped=True`.

### 5.4. Batches and parallelism

```python
dataset = ko.io.PairedFolder("data/images", "data/masks", reference_suffix="_segmentation.png")

results = ko.run_batch(pipeline, dataset, executor=ko.exec.Process(workers=8), cache=ko.DiskCache(".cache"))
```

The executor is swappable: `Serial` (debugging), `Thread` (OpenCV and NumPy release the GIL in most operations) and `Process`. `Parallel` branches use the executor from the `RunContext`.

### 5.5. Experiments

```python
variants = ko.experiments.ablation(pipeline)  # 2^n flag combinations, "full" first
variants += ko.experiments.grid({"smooth_channel": {"sigma": [2, 4, 16]}})
variants += ko.experiments.sensitivity({"refine.closing": {"size": [3, 25, 61]}})  # one parameter at a time

table = ko.Experiment(pipeline, variants, metrics=[ko.metrics.dice, ko.metrics.jaccard]).run(dataset)
table.summary("dice")  # mean, std, median, bootstrap CI per variant
table.compare("full", "without smooth_channel")  # paired difference, CI, Wilcoxon, rank-biserial r
table.against("full")  # every variant against "full", Holm-adjusted p-values
table.save("results/")  # results.csv and means.csv
```

Parameters are changed by path (`ko.configure(pipeline, "refine.closing", size=25)`), so a variant never rebuilds the pipeline by hand. Ablation reuses the prefix cache: combinations that start with the same enabled steps compute that prefix only once (the optimization from part 4 of the PDI project, made generic). `Experiment` is a plain class: its phases are short enough that a state machine would add ceremony without adding structure.

### 5.6. Configuration files

```yaml
# pipeline.yaml
name: segmentation
flags: {smooth_channel: true, remove_hair: false}
steps:
  - {op: ops.geometry.standardize, args: {longest: 1024}}
  - {op: ops.color.channel, args: {name: saturation}, into: extras.s}
  - {op: smooth_channel, args: {sigma: 8}}            # a step registered with ko.register
  - {op: ops.threshold.otsu, inputs: [extras.s], into: mask}
  - name: refine                                      # a nested pipeline
    steps:
      - {op: ops.morph.closing, args: {size: 9}, inputs: [mask]}
```

`ko.PipelineSpec` reads and writes this format (`load`, `save`, `build`, `from_node`). `op` is a function in `kiroshi.ops`, any importable function (`package.module:function`) or a registered step. The input list is called `inputs` and not `on` because YAML 1.1 reads `on` as a boolean. Linear pipelines, nested pipelines and parallel blocks can be described; guarded machines and custom merge functions stay in code:

```yaml
  - parallel: shape            # ko.Parallel: every branch reads the same frame
    merge: strict              # strict | last_wins | namespaced
    flag: measure
    branches:
      hull: {op: ops.contour.convex_hull, inputs: [contour], into: extras.hull}
      size:                    # a branch can be a sub-pipeline, named after the branch
        steps:
          - {op: ops.contour.area, inputs: [contour], into: meta.area}
```

## 6. State machine

- **States** are `Node`s. A `Machine` is also a `Node`, so machines nest.
- **Transitions** have an optional guard. The first guard that holds fires, in insertion order.
- **Declarative and validated on construction.** A `Machine` is a frozen model built in one call. Its validator rejects unknown states, unreachable states, dead ends, shadowed guards and cycles with no way out, raising `InvalidMachineError`. Sub-machines are validated when they are built, so a composed machine is always valid.
- **A global step limit** per run guards against accidental cycles.
- **Hierarchical tracing:** each `TraceEvent` has a `path` (`("segmentation", "refine", "opening")`) and `children`. `flat()` lists everything in execution order; `tree()` returns the tree.
- **Mermaid:** `to_mermaid(deep=True)` draws sub-machines as composite states.

## 7. Feature flags

- Any `Node` may declare `flag="name"`. Without a flag it always runs.
- `Flags` is a pydantic model with the state of each flag. Sources, from lowest to highest priority: defaults in code, a YAML file, environment variables (`KIROSHI_FLAG_SMOOTH_CHANNEL=0`) and arguments to `ko.run`.
- **Parallel merge:** by default (`ko.merge.strict`) the branches' outputs are combined field by field and a `MergeConflictError` is raised if two branches wrote the same field or the same `extras`/`meta` key. Other policies (`ko.merge.last_wins`, `ko.merge.namespaced`) are opt-in.
- `ko.flags_of(pipeline)` lists a pipeline's flags, including those inside sub-machines, and reports duplicate names.
- Ablation is just a generator of `Flags`.

## 8. Library wrapping

- **`kiroshi.ops`:** one namespace per topic, always with the same type conventions (section 2). Every operation is a pure function (`ops.morph.closing(mask, 9)`). Any of them becomes a pipeline step with `ko.apply`, which also says which frame fields it reads and writes: `ko.apply(ops.threshold.otsu).on("extras.saturation", into="mask")`. Keyword names are checked against the function's signature when the step is built. A source ending in `?` (`"extras.valid?"`) is optional: when it is missing the function receives `None`.
- **`kiroshi.io`:** reading and writing, with the BGR <-> RGB and 0/255 <-> `bool` conversions in a single place.
- **`kiroshi.metrics`:** segmentation metrics (Dice, Jaccard, pixel confusion matrix, HD95) as functions that satisfy the `Metric` protocol.
- **`kiroshi.viz`:** the `Plotter` protocol separates what to draw from how to draw it. `ko.viz.use("seaborn" | "matplotlib")` switches the backend globally; `with ko.viz.using("seaborn"):` switches it for a block. The high-level views (`overlay`, `grid`, `trail`, `animate`) only talk to the `Plotter`. The default palette is colorblind-safe.

### 8.1. Coverage

The `ops` namespaces are organized by task, not by library. The table maps what a project usually imports from each library to where it lives in kiroshi:

| Task | Usually done with | kiroshi |
| --- | --- | --- |
| Read/write images and video, color order | `cv2.imread`, `cv2.VideoCapture`, `cv2.cvtColor(..., BGR2RGB)` | `ko.io` |
| dtype, range and stacking | `np.clip`, `astype`, `np.stack`, `cv2.normalize` | `ko.array` |
| Color spaces and channels | `cv2.cvtColor`, `cv2.split` | `ko.ops.color` |
| Smoothing and denoising | `cv2.GaussianBlur`, `medianBlur`, `bilateralFilter`, `fastNlMeansDenoising` | `ko.ops.filters` |
| Morphology | `cv2.morphologyEx`, `getStructuringElement` | `ko.ops.morph` |
| Thresholding and region growing | `cv2.threshold`, `adaptiveThreshold`, `floodFill` | `ko.ops.threshold` |
| Edges and gradients | `cv2.Canny`, `Sobel`, `Scharr`, `Laplacian` | `ko.ops.edges` |
| Connected components and regions | `cv2.connectedComponentsWithStats`, `floodFill` | `ko.ops.regions` |
| Contours and shape | `cv2.findContours`, `approxPolyDP`, `moments`, `convexHull` | `ko.ops.contour` |
| Geometry | `cv2.resize`, `warpAffine`, `warpPerspective`, `flip`, `copyMakeBorder` | `ko.ops.geometry` |
| Histograms and contrast | `cv2.calcHist`, `equalizeHist`, `createCLAHE`, `calcBackProject` | `ko.ops.histogram` |
| Frequency domain | `np.fft`, `cv2.dft` | `ko.ops.frequency` |
| Classic transforms | `cv2.distanceTransform`, `HoughLinesP`, `HoughCircles`, `watershed`, `matchTemplate` | `ko.ops.transforms` |
| Features and matching | `cv2.ORB_create`, `SIFT_create`, `BFMatcher`, `findHomography` | `ko.ops.features` |
| Inpainting | `cv2.inpaint` | `ko.ops.inpaint` |
| Drawing on images | `cv2.line`, `rectangle`, `putText`, `drawContours` | `ko.ops.draw` |
| Figures | `plt.subplots`, `imshow`, `contour`, `hist`, seaborn plots | `ko.viz` |
| Metrics | hand-written Dice/Jaccard/confusion counts | `ko.metrics` |

Every `ops` function has a fixed signature style: the array first, then keyword parameters with defaults, returning a new array of a documented type. OpenCV's flags and magic integers become `enum.StrEnum`s (`ko.ops.morph.Shape.ELLIPSE`, `ko.ops.inpaint.Method.TELEA`).

## 9. Execution and reproducibility

- `RunContext` carries flags, observers, cache and executor; it is passed explicitly or set with `with ko.context(...)`.
- Every batch run can write `environment.json` (package versions, seed, flags, pipeline spec).
- Cache keys are chained: the root frame is hashed once, and each step's output key is derived from its input key and the step's fingerprint (function and parameters), so arrays are never re-hashed. Only plain steps are cached, and steps built from lambdas or nested functions are skipped because their names do not identify them. `MemoryCache` is per process; `DiskCache` is shared between processes and runs.
- `ko.exec.Process` pickles tasks: nodes must be importable (no lambdas), and `ko.run_batch` passes flags and cache to each task explicitly.

## 10. GPU (planned, not implemented)

**Status:** documented only. There is no NVIDIA GPU available to test on, and GPU code that is never run breaks silently, so nothing ships until it can run in tests. The `Backend` and its implementations in the diagram of section 4 are this plan, not existing code.

**Why the current design does not need to change:**

- `ops` are pure functions (arrays in, arrays out) behind one module per task, so each can get a second implementation without touching its callers.
- `core` (machines, flags, tracing, merge) never computes on pixels. Only three places touch array contents and would need a device-aware path: `Frame` validation (dtype and shape only, already device-agnostic), the cache's content hash (`tobytes`, which needs the array on the host) and `io`/`viz` (which need host arrays anyway).

**Plan:**

1. `Backend` protocol in `kiroshi/backend.py`: `xp` (the array module), `to_device(array)`, `to_host(array)`, and a name used in the trace.
2. Two candidate backends:
   - **CuPy** (NVIDIA, CUDA): `cupy` arrays, with `cupyx.scipy.ndimage` for filters, morphology, labelling and distance transforms. Needs NVIDIA hardware to test.
   - **OpenCV T-API** (`cv2.UMat`, OpenCL): runs on integrated Intel/AMD GPUs too, so it could be tested on a laptop. It covers the `cv2` functions `ops` already wraps, but only those: NumPy code paths stay on the CPU.
3. Dispatch per operation: `ops` functions look at the input array type (NumPy, CuPy, `UMat`) and call the matching implementation; an operation without one copies to the host, runs on the CPU and records the transfer in the trace, so slow paths are visible.
4. `ko.context(backend="cupy")` moves the root frame to the device once and `io`/`viz` move results back, so pipelines and steps written today keep working unchanged.
5. Tests: the NumPy path keeps running everywhere; GPU tests are marked and run only on a machine that has the device.

## 11. Tooling

- Python 3.13 or newer (developed on 3.15), managed with `uv` (`pyproject.toml`, `uv.lock`).
- CI runs locally, not on a hosted service: `just check` runs lint, types, complexity, the tests on 3.13, 3.14 and 3.15, the tests with the oldest allowed dependency versions, the synthetic demos as smoke tests, the built wheel in a clean environment and the docs build.
- Documentation site built with Zensical (`zensical.toml`, `just docs`): a guide, the demos and an API reference generated by mkdocstrings. Every Python example in the docs runs as a test (`tests/test_docs.py`), and the site is published from a maintainer's machine to the `gh-pages` branch (`just docs-deploy`).
- `ruff` (format and lint), `pyright` in strict mode, `pytest` with `hypothesis` for the core invariants, `xenon` (radon) with a complexity limit of A.
- Distribution: the name `kiroshi` is already taken on PyPI; the package is `kiroshi-optics`, imported as `kiroshi`, MIT-licensed, released from a maintainer's machine with `just release` (TestPyPI first; see `RELEASING.md`).
- Dependencies: `numpy`, `opencv-python-headless`, `pydantic`, `pandas`, `matplotlib`; `seaborn`, `scipy`, `scikit-image`, `pyyaml` and `imageio` as extras (`kiroshi-optics[seaborn]`, `[stats]`, `[skimage]`, `[yaml]`, `[anim]`). Lower bounds are the oldest versions the tests pass with (`just lowest`), not the newest ones.

## 12. Roadmap

| Phase | Deliverable |
| --- | --- |
| 0 | Skeleton with `uv`, local CI (lint, types, complexity, tests), this document (done) |
| 1 | Core: `Frame`, `Params`, `@step`, `Machine`, `Pipeline`, `Parallel` (merge policies), `Flags`, `Trace`, `run`, `context`, `flags_of`, `to_mermaid`; serial and thread executors (done) |
| 2 | `types`, `array`, `io`, datasets, `ops` (by task, section 8.1) with `ko.apply`, `metrics`, `viz` (matplotlib and seaborn, trails, GIFs), process executor, `run_batch`, memory and disk caches (done) |
| 3 | Experiments (grid, ablation, sensitivity), `ResultTable` and statistics, `ko.configure`; YAML/JSON `PipelineSpec` (done) |
| 4 | MP4 animations, API documentation (done); packaging for PyPI: license, metadata, lowest-version and wheel checks, release recipe (done); first public release |
| later | GPU backends (section 10), once there is hardware to test them |
| done | Port of the PDI project's final pipeline as an acceptance test (`demo/`): masks and shape measures identical on the 100 validation images |

## 13. Decisions

| Question | Decision |
| --- | --- |
| Free named layers or fixed fields in `Frame`? | Fixed fields (`image`, `mask`, `contour`, `reference`) plus `extras` and `meta` (section 4.1) |
| Default merge policy for `Parallel`? | Fail on conflicting fields or keys (`ko.merge.strict`) |
| Mutable `Machine` builder or declarative construction? | Declarative, in one call, validated on construction |
| Should `Frame` be a pydantic model? | Yes, frozen, with `arbitrary_types_allowed` and cheap validators; `replace` skips revalidation |
