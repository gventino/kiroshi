Opinionated, typed image processing on top of OpenCV, NumPy, matplotlib and pandas: pipelines as state
machines with feature flags, parallel blocks, tracing, caching and experiments.

```python
import kiroshi as ko
from kiroshi import ops

segment = ko.Pipeline.linear(
    [
        ko.apply(ops.color.channel, name=ops.color.Channel.SATURATION).on("image", into="extras.s"),
        ko.apply(ops.filters.gaussian, sigma=8).on("extras.s").with_flag("smooth"),
        ko.apply(ops.threshold.otsu).on("extras.s", into="mask"),
    ],
    name="segment",
)
result = ko.run(segment, ko.Frame(image=ko.io.read("lesion.jpg")), flags={"smooth": False})
```

## Where things are

| Module | What it holds |
| --- | --- |
| `kiroshi` (`ko`) | `Frame`, `@ko.step`, `ko.apply`, `Machine` / `Pipeline`, `Parallel`, `Flags`, `run`, `run_batch`, `trace`, `trace_batch`, `check`, `context` |
| `kiroshi.ops` | typed pure functions by task: `color`, `filters`, `morph`, `threshold`, `regions`, `contour`, `geometry`, `edges`, `features`, `transforms`, `frequency`, `histogram`, `draw`, `inpaint` |
| `kiroshi.io` | images, masks and videos; `ImageFolder`, `PairedFolder`, `Samples` |
| `kiroshi.exec`, `kiroshi.cache` | `Serial` / `Thread` / `Process` executors; `MemoryCache`, `DiskCache` |
| `kiroshi.experiments` | variants (`ablation`, `grid`, `sensitivity`, `product`), `Experiment`, `ResultTable` with statistics |
| `kiroshi.metrics` | Dice, Jaccard, precision, recall, HD95, ... |
| `kiroshi.tables` | pandas tables of results, traces, datasets and flags, and back to samples |
| `kiroshi.viz` | images, overlays, trails, GIF/MP4 animations, data plots (matplotlib or seaborn backend) |
| `kiroshi.spec` | pipelines and machines as YAML/JSON (`PipelineSpec`, `MachineSpec`, `ko.register*`) |
| `kiroshi.errors` | `StepError` (where and with what input a step failed), `WiringError`, ... |

## Tutorials

The demos are the tutorials: each is one commented script, and together they use every major feature.
Read them in this order (all in [`demo/`](https://github.com/gventino/kiroshi/tree/master/demo)):

1. **`classic_vision.py`** (synthetic data): `ko.apply` over `ko.ops`, nested pipelines, a parallel block
   with `namespaced` merge, `validate_frames` and declared `reads`/`writes` checked by `ko.check`.
2. **`segment_lesions.py`**: a full segmentation pipeline with custom `@ko.step`s, feature flags, tracing
   (`viz.trail`, `viz.animate`), a YAML spec, `ko.tables` and a "remove one step" ablation evaluated at the
   original resolution.
3. **`lesion_features.py`**: measures in a `strict` parallel block and their table (`ko.tables.of_results`).
4. **`adaptive_segmentation.py`**: a `ko.Machine` with guarded transitions, built from YAML with registered
   guards and functions; flags from the environment.
5. **`parameter_study.py`**: experiments (ablation, grid, sensitivity, product) run in processes with a
   progress line, `ResultTable` statistics and a heatmap of a two-parameter grid.
6. **`video_tracking.py`** (synthetic data): videos, `last_wins` merge, `DiskCache` reused between runs and
   step timings from `ko.trace_batch` / `ko.tables.step_times`.

The design and its reasons are in [`DESIGN.md`](https://github.com/gventino/kiroshi/blob/master/DESIGN.md).
