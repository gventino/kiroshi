"""`Experiment`: evaluates variants of a pipeline on a dataset; `ResultTable`: the results and their statistics."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from kiroshi import ops
from kiroshi.cache import Cache, MemoryCache
from kiroshi.core.apply import read_field
from kiroshi.core.frame import Frame
from kiroshi.core.node import Node
from kiroshi.core.runtime import context, current, execute_root
from kiroshi.core.wiring import check
from kiroshi.data import Sample
from kiroshi.exec import Executor, Serial
from kiroshi.experiments import stats
from kiroshi.experiments.variants import Variant
from kiroshi.metrics import DEFAULT_METRICS, Metric, evaluate, names
from kiroshi.progress import progress_line
from kiroshi.types import Mask

VARIANT, SAMPLE = "variant", "sample"

type Measures = Callable[[Frame], Mapping[str, float]]
type Resolution = Literal["output", "input"]
"""Where masks are compared: at the pipeline's output size, or at the input's (original) size."""


class Experiment:
    """Runs every variant on every sample and scores `prediction` against `reference` with `metrics`.

    `measures` adds columns computed from each output frame (for example `lambda f: {"area": f.meta["area"]}`).
    Samples are processed one at a time (in parallel with `executor`): each sample runs every variant with a
    cache of its own, so steps shared by several variants run once per sample and memory stays bounded by
    one sample's frames. Pass a `DiskCache` as `cache` to also reuse results between runs.
    """

    def __init__(
        self,
        pipeline: Node,
        variants: Sequence[Variant],
        metrics: Sequence[Metric] = DEFAULT_METRICS,
        measures: Measures | None = None,
        fields: tuple[str, str] = ("mask", "reference"),
        resolution: Resolution = "output",
    ) -> None:
        if len({variant.label for variant in variants}) != len(variants):
            raise ValueError("variant labels must be unique")
        self.pipeline, self.variants, self.metrics, self.measures = pipeline, list(variants), list(metrics), measures
        self.prediction, self.reference = fields
        self.resolution = resolution
        self.configured = [(variant, variant.apply_to(pipeline)) for variant in self.variants]

    def run(
        self,
        dataset: Iterable[Sample],
        executor: Executor | None = None,
        cache: Cache | None = None,
        progress: bool = False,
        backend: str | None = None,
    ) -> ResultTable:
        """Every variant on every sample. Each variant's wiring is checked first against the first sample.

        `backend` (default: the enclosing context's) is where the pipelines run; scores are computed on the host.
        """
        samples = list(dataset)
        self.check(samples)
        with context(backend=backend):
            task = partial(_evaluate_sample, self, cache, current().backend)
        on_done = progress_line(len(samples), "experiment", progress)
        return self._table((executor or Serial()).map(task, samples, on_done))

    def _table(self, per_sample: list[list[dict[str, Any]]]) -> ResultTable:
        """Rows grouped by variant (in the variants' order), samples in dataset order."""
        order = {variant.label: index for index, variant in enumerate(self.variants)}
        rows = sorted((row for rows in per_sample for row in rows), key=lambda row: order[row[VARIANT]])
        return ResultTable(pd.DataFrame(rows), names(self.metrics))

    def check(self, samples: Sequence[Sample]) -> None:
        """Raises `WiringError` if a variant reads a field that nothing writes (with its flags)."""
        for variant, node in self.configured if samples else []:
            check(node, samples[0].frame, variant.flags)

    def evaluate(self, sample: Sample, cache: Cache) -> list[dict[str, Any]]:
        """One row per variant for one sample."""
        rows: list[dict[str, Any]] = []
        for variant, node in self.configured:
            with context(flags=variant.flags, cache=cache):
                frame = execute_root(node, sample.frame)
            original = sample.frame if self.resolution == "input" else None
            rows.append(
                {VARIANT: variant.label, SAMPLE: sample.id, **variant.columns(), **self._scores(frame, original)}
            )
        return rows

    def _scores(self, frame: Frame, original: Frame | None) -> dict[str, Any]:
        """Metrics against the output's reference, or against the input's (prediction resized) for `input`."""
        measured = dict(self.measures(frame)) if self.measures is not None else {}
        reference = read_field(original or frame, self.reference)
        if reference is None:
            return measured
        prediction = read_field(frame, self.prediction)
        predicted = _sized(prediction, reference) if prediction is not None else np.zeros_like(reference)
        return evaluate(predicted, reference, self.metrics) | measured


def _sized(prediction: Mask, reference: Mask) -> Mask:
    """The prediction at the reference's size (nearest neighbour), so masks of any resolution compare."""
    height, width = reference.shape[:2]
    return prediction if prediction.shape[:2] == (height, width) else ops.geometry.resize(prediction, (width, height))


def _evaluate_sample(experiment: Experiment, cache: Cache | None, backend: str, sample: Sample) -> list[dict[str, Any]]:
    """Module-level so that it pickles for `ko.exec.Process`; the default cache lives only for this sample."""
    with context(backend=backend):
        return experiment.evaluate(sample, cache if cache is not None else MemoryCache(max_bytes=None))


class ResultTable:
    """One row per (variant, sample). Comparisons are paired by sample."""

    def __init__(self, data: pd.DataFrame, metrics: Sequence[str]) -> None:
        self.data, self.metrics = data, list(metrics)

    @property
    def variants(self) -> list[str]:
        return list(dict.fromkeys(self.data[VARIANT].tolist()))

    def values(self, variant: str, metric: str) -> pd.Series:
        """`metric` per sample for one variant, indexed by sample."""
        rows = self.data[self.data[VARIANT] == variant]
        if rows.empty:
            raise KeyError(f"no variant {variant!r}; variants: {self.variants}")
        return rows.set_index(SAMPLE)[metric]

    def means(self) -> pd.DataFrame:
        """Mean of every metric, one row per variant (in run order)."""
        return self.data.groupby(VARIANT, sort=False)[self.metrics].mean()

    def summary(self, metric: str = "dice") -> pd.DataFrame:
        """Mean, standard deviation, median and 95% bootstrap interval of `metric` per variant."""
        return pd.DataFrame([self._summary_row(variant, metric) for variant in self.variants]).set_index(VARIANT)

    def _summary_row(self, variant: str, metric: str) -> dict[str, Any]:
        values = self.values(variant, metric).to_numpy(np.float64)
        low, high = stats.bootstrap_ci(values)
        return {
            VARIANT: variant,
            "n": values.size,
            "mean": values.mean(),
            "std": values.std(ddof=1) if values.size > 1 else 0.0,
            "median": float(np.median(values)),
            "ci_low": low,
            "ci_high": high,
        }

    def compare(self, a: str, b: str, metric: str = "dice") -> dict[str, float]:
        """Paired difference `a - b`: mean, bootstrap interval, Wilcoxon p, rank-biserial r and win counts."""
        first, second = self.values(a, metric).align(self.values(b, metric), join="inner")
        differences = (first - second).to_numpy(np.float64)
        low, high = stats.bootstrap_ci(differences)
        return {
            "difference": float(differences.mean()),
            "ci_low": low,
            "ci_high": high,
            "p": stats.wilcoxon(differences),
            "effect": stats.rank_biserial(differences),
            "better": int((differences > 0).sum()),
            "worse": int((differences < 0).sum()),
        }

    def against(self, reference: str, metric: str = "dice") -> pd.DataFrame:
        """Every other variant compared with `reference`, with Holm-adjusted p-values."""
        others = [variant for variant in self.variants if variant != reference]
        table = pd.DataFrame(
            [{VARIANT: other, **self.compare(other, reference, metric)} for other in others]
        ).set_index(VARIANT)
        table["p_holm"] = stats.holm(table["p"].to_numpy(np.float64))
        return table

    def ranking(self, metric: str = "dice") -> pd.DataFrame:
        """Variants from best to worst mean `metric`."""
        return self.summary(metric).sort_values("mean", ascending=False)

    def save(self, folder: str | Path) -> Path:
        """Writes `results.csv` (every row) and `means.csv`."""
        target = Path(folder)
        target.mkdir(parents=True, exist_ok=True)
        self.data.to_csv(target / "results.csv", index=False)
        self.means().to_csv(target / "means.csv")
        return target

    @classmethod
    def load(cls, folder: str | Path, metrics: Sequence[str]) -> ResultTable:
        return cls(pd.read_csv(Path(folder) / "results.csv"), metrics)
