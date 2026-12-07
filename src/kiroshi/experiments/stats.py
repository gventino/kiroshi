"""Statistics for paired comparisons: bootstrap confidence intervals, Wilcoxon, effect size and Holm."""

from collections.abc import Sequence
from importlib import import_module
from typing import Any

import numpy as np
from numpy.typing import NDArray

_CHUNK = 1000


def bootstrap_ci(
    values: Sequence[float] | NDArray[Any], confidence: float = 0.95, resamples: int = 10_000, seed: int = 42
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval of the mean."""
    data = np.asarray(values, np.float64)
    if data.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.concatenate(
        [data[rng.integers(0, data.size, (size, data.size))].mean(axis=1) for size in _chunks(resamples)]
    )
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return float(low), float(high)


def _chunks(total: int) -> list[int]:
    return [min(_CHUNK, total - start) for start in range(0, total, _CHUNK)]


def wilcoxon(differences: Sequence[float] | NDArray[Any]) -> float:
    """Two-sided p-value of the Wilcoxon signed-rank test (1 when every difference is zero). Needs scipy."""
    data = np.asarray(differences, np.float64)
    if not np.any(data):
        return 1.0
    scipy_stats: Any = import_module("scipy.stats")
    return float(scipy_stats.wilcoxon(data).pvalue)


def rank_biserial(differences: Sequence[float] | NDArray[Any]) -> float:
    """Matched-pairs rank-biserial correlation in [-1, 1] (zero differences are ignored)."""
    data = np.asarray(differences, np.float64)
    data = data[data != 0]
    if data.size == 0:
        return 0.0
    ranks = np.argsort(np.argsort(np.abs(data))) + 1.0
    return float((ranks[data > 0].sum() - ranks[data < 0].sum()) / ranks.sum())


def holm(pvalues: Sequence[float] | NDArray[Any]) -> NDArray[np.float64]:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    data = np.asarray(pvalues, np.float64)
    order = np.argsort(data)
    scaled = data[order] * (data.size - np.arange(data.size))
    adjusted = np.minimum(np.maximum.accumulate(scaled), 1.0)
    result = np.empty_like(adjusted)
    result[order] = adjusted
    return result
