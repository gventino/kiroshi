# Plots and tables

```python
import kiroshi as ko
from kiroshi import ops

segment = ko.Pipeline.linear(
    [
        ko.apply(ops.color.channel, name=ops.color.Channel.SATURATION).on("image", into="extras.s"),
        ko.apply(ops.threshold.otsu).on("extras.s", into="mask"),
        ko.apply(ops.regions.fill_holes).on("mask"),
    ],
    name="segment",
)
samples = list(ko.PairedFolder("images/", "masks/", suffix="_segmentation.png"))
result = ko.run(segment, samples[0].frame)
```

## Images

Every function returns a matplotlib `Figure`; `ko.viz.save(figure, path)` writes and closes it. Functions
that draw one panel also take `ax=` to draw into an existing figure.

| Function | Draws |
| --- | --- |
| `show(image, title)` | An image (gray images in gray) |
| `grid({title: image}, columns)` | Several images side by side |
| `overlay(image, mask)` | A mask over its image |
| `compare(image, prediction, reference)` | Agreement and both kinds of error in different colors |
| `trail(trace)` | Every step of a run ([flags and tracing](flags-and-tracing.md)) |
| `animate(trace, path)` | The same as a GIF or MP4 |

```python
ko.viz.save(ko.viz.compare(result.image, result.mask, result.reference, title="lesion"), "compare.png")

figure, axes = ko.viz.figure(panels=2, columns=2)
ko.viz.show(result.image, "image", ax=axes[0])
ko.viz.overlay(result.image, result.mask, "mask", ax=axes[1])
ko.viz.save(figure, "panels.png")
```

`ko.ops.draw` has the same drawings as arrays (`overlay`, `outline`, `rectangle`), for writing images or
videos instead of figures.

## Data plots

`lines`, `bars`, `histogram`, `boxes` and `heatmap` take a DataFrame and column names. They are drawn by a
backend, matplotlib by default or seaborn with the `seaborn` extra, chosen for the whole program or for a
block:

```python
table = ko.Experiment(segment, ko.experiments.grid({"otsu": {"above": [True, False]}})).run(samples)

ko.viz.use("seaborn")
ko.viz.save(ko.viz.boxes(table.data, x="variant", y="dice", title="Dice per variant"), "boxes.png")

with ko.viz.using("matplotlib"):
    ko.viz.save(ko.viz.bars(table.means().reset_index(), x="variant", y="dice"), "bars.png")
```

`heatmap(data, x, y, value)` averages `value` over each `(x, y)` cell, which suits two-parameter grids.

The image views take arrays and frames on any backend: arrays on a GPU are copied to the host before they are
drawn, so traces of GPU runs go straight to `trail` and `animate`. `ko.io.write` and `ko.io.write_video` do
the same.

## Tables

`ko.tables` turns kiroshi objects into pandas DataFrames:

| Function | One row per |
| --- | --- |
| `of_results(samples, meta=None)` | Output sample, with its `meta` values |
| `of_dataset(samples)` | Sample: size, channels, whether it has a reference, its extras and meta keys |
| `of_trace(trace)` | Node a run went through: path, depth, seconds, skipped, fields written, CPU fallbacks (`transfers`; a pipeline's row includes its steps', as for `seconds`) |
| `step_times(traces)` | Step, over many traces: calls, total and mean seconds, share of the time |
| `of_flags(node)` | Flag and node it switches |
| `samples(table, image, reference)` | (the other way) Samples from a table of paths |

```python
print(ko.tables.of_dataset(samples))
print(ko.tables.of_flags(segment))
```
