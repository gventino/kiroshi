# Experiments

An experiment runs several *variants* of a pipeline on every sample of a dataset, scores each output against
the ground truth, and compares the variants with paired statistics.

```python
import kiroshi as ko
from kiroshi import ops

segment = ko.Pipeline.linear(
    [
        ko.apply(ops.color.channel, name=ops.color.Channel.SATURATION).on("image", into="extras.s"),
        ko.apply(ops.filters.gaussian, sigma=2).on("extras.s").with_flag("smooth"),
        ko.apply(ops.threshold.otsu).on("extras.s", into="mask"),
        ko.apply(ops.morph.opening, size=5).on("mask").with_flag("open"),
        ko.apply(ops.regions.fill_holes).on("mask").with_flag("fill"),
    ],
    name="segment",
)
samples = list(ko.PairedFolder("images/", "masks/", suffix="_segmentation.png"))
```

## Variants

A `ko.experiments.Variant` is a label, flag states and parameter overrides. They are usually generated:

| Function | Variants |
| --- | --- |
| `ablation(node, flags=None)` | Every on/off combination of the flags, starting with `full` |
| `grid({path: {param: values}})` | Every combination of the values |
| `sensitivity({path: {param: values}})` | One parameter at a time, the others unchanged |
| `product(first, second)` | Every variant of `first` combined with every variant of `second` |
| `baseline(label)` | The pipeline as it is |

```python
from kiroshi import experiments as kx

ablation = kx.ablation(segment, flags=["open", "fill"])
print([variant.label for variant in ablation])  # ['full', 'without fill', 'without open', 'none of open, fill']

grid = kx.grid({"gaussian": {"sigma": [1, 2, 4]}, "opening": {"size": [3, 7]}})
sensitivity = kx.sensitivity({"gaussian": {"sigma": [1, 4]}, "opening": {"size": [3, 9]}})
```

## Running

`ko.Experiment(pipeline, variants)` scores `mask` against `reference` with Dice, Jaccard, precision, recall,
specificity and accuracy by default. Each sample runs every variant with a cache of its own, so the steps the
variants share run once per sample:

```python
experiment = ko.Experiment(
    segment,
    ablation,
    measures=lambda frame: {"area": int(frame.mask.sum())},  # extra columns from each output
)
table = experiment.run(samples, executor=ko.exec.Thread(), progress=True)
```

- `metrics=[...]` takes any functions from `(prediction, reference)` to a number, such as
  `ko.metrics.hd95`.
- `resolution="input"` scores at the size of the original reference mask, for pipelines that resize.
- `fields=("mask", "reference")` chooses which fields are compared.
- Before running, each variant's wiring is checked against the first sample.
- `backend="cupy"` runs the variants on the GPU (see [GPU](gpu.md)); the scores are always computed on the
  host. Variants share a per-sample cache, and cache keys include the backend, so a GPU experiment never
  reuses CPU results.

## Results

`ResultTable` holds one row per sample and variant (`table.data` is the DataFrame) and answers the usual
questions:

```python
print(table.summary("dice"))  # mean, median, std and a bootstrap 95% interval per variant
print(table.ranking("dice"))  # variants by mean
print(table.against("full", "dice"))  # each variant against "full": paired difference, Wilcoxon, Holm
print(table.compare("full", "without open", "dice"))
```

`against` needs the `stats` extra (SciPy). `table.save(folder)` writes the rows and the summaries as CSV,
and `ResultTable.load(folder, metrics)` reads them back.

## Metrics and statistics on their own

```python
import numpy as np

from kiroshi.experiments import stats

result = ko.run(segment, samples[0].frame)
print(ko.metrics.evaluate(result.mask, result.reference))
print(ko.metrics.hd95(result.mask, result.reference))

differences = np.array([0.02, 0.01, 0.03, -0.01, 0.02, 0.04])
print(stats.bootstrap_ci(differences), stats.wilcoxon(differences), stats.holm([0.01, 0.04, 0.03]))
```
