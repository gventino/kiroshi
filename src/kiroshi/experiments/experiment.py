"""`Experiment`: evaluates variants of a pipeline on a dataset; `ResultTable`: the results and their statistics."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from kiroshi.api import run_batch
from kiroshi.cache import Cache, MemoryCache
from kiroshi.core.apply import read_field
from kiroshi.core.frame import Frame
from kiroshi.core.node import Node
from kiroshi.data import Sample
from kiroshi.exec import Executor
from kiroshi.experiments import stats
from kiroshi.experiments.variants import Variant
from kiroshi.metrics import DEFAULT_METRICS, Metric, evaluate, names

VARIANT, SAMPLE = "variant", "sample"

type Measures = Callable[[Frame], Mapping[str, float]]


class Experiment:
    """Runs every variant on every sample and scores `prediction` against `reference` with `metrics`.

    `measures` adds columns computed from each output frame (for example `lambda f: {"area": f.meta["area"]}`).
    Variants share a cache (a `MemoryCache` by default), so steps common to several variants run once.
    """

    def __init__(
        self,
        pipeline: Node,
        variants: Sequence[Variant],
        metrics: Sequence[Metric] = DEFAULT_METRICS,
        measures: Measures | None = None,
        fields: tuple[str, str] = ("mask", "reference"),
    ) -> None:
        if len({variant.label for variant in variants}) != len(variants):
            raise ValueError("variant labels must be unique")
        self.pipeline, self.variants, self.metrics, self.measures = pipeline, list(variants), list(metrics), measures
        self.prediction, self.reference = fields

    def run(
        self, dataset: Iterable[Sample], executor: Executor | None = None, cache: Cache | None = None
    ) -> ResultTable:
        samples, shared = list(dataset), cache if cache is not None else MemoryCache()
        rows = [row for variant in self.variants for row in self._rows(variant, samples, executor, shared)]
        return ResultTable(pd.DataFrame(rows), names(self.metrics))

    def _rows(
        self, variant: Variant, samples: list[Sample], executor: Executor | None, cache: Cache
    ) -> list[dict[str, Any]]:
        node = variant.apply_to(self.pipeline)
        outputs = run_batch(node, samples, flags=variant.flags, executor=executor, cache=cache)
        return [
            {VARIANT: variant.label, SAMPLE: out.id, **variant.columns(), **self._scores(out.frame)} for out in outputs
        ]

    def _scores(self, frame: Frame) -> dict[str, Any]:
        measured = dict(self.measures(frame)) if self.measures is not None else {}
        reference = read_field(frame, self.reference)
        if reference is None:
            return measured
        prediction = read_field(frame, self.prediction)
        predicted = prediction if prediction is not None else np.zeros_like(reference)
        return evaluate(predicted, reference, self.metrics) | measured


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
