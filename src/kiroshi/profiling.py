"""`ko.profile`: the same pipeline on several backends, step by step, to choose one with numbers.

There is no automatic choice between the CPU and a GPU: whether a step is faster on the GPU depends on the
operation, the image size and, above all, on whether its neighbours also run there (each fallback to the
CPU copies the frame twice). This table shows all three for the pipeline and the frame at hand.
"""

from collections.abc import Mapping, Sequence
from statistics import median
from time import perf_counter

import pandas as pd

from kiroshi import backend
from kiroshi.api import trace
from kiroshi.core.flags import Flags
from kiroshi.core.frame import Frame
from kiroshi.core.node import Node
from kiroshi.core.trace import Trace

TOTAL = "(whole run)"


def profile(
    node: Node,
    frame: Frame,
    backends: Sequence[str] | None = None,
    repeat: int = 5,
    flags: Flags | Mapping[str, bool] | None = None,
) -> pd.DataFrame:
    """Median milliseconds of each plain step on each backend (after one warm-up run), with the number of
    operations that fell back to the CPU in it, and the speedup over the first backend.

    `backends` defaults to every backend available here (`ko.backend.available()`). The last row is the
    whole run, including moving the frame to the backend and back.
    """
    names = list(backends) if backends is not None else backend.available()
    columns = [_measure(node, frame, name, repeat, flags) for name in names]
    table = pd.concat(columns, axis=1)
    for name in names[1:]:
        table[f"{name} speedup"] = table[f"{names[0]} ms"] / table[f"{name} ms"]
    return table


def _measure(
    node: Node, frame: Frame, name: str, repeat: int, flags: Flags | Mapping[str, bool] | None
) -> pd.DataFrame:
    trace(node, frame, flags=flags, backend=name)
    runs = [_timed_trace(node, frame, name, flags) for _ in range(max(repeat, 1))]
    times = pd.DataFrame([_step_times(recorded) for recorded, _ in runs]).median() * 1000
    times[TOTAL] = median(seconds for _, seconds in runs) * 1000
    fallbacks = pd.Series(_fallbacks(runs[0][0]), dtype=int)
    fallbacks[TOTAL] = int(fallbacks.sum())
    return pd.DataFrame(
        {f"{name} ms": times, f"{name} fallbacks": fallbacks.reindex(times.index).fillna(0).astype(int)}
    )


def _timed_trace(node: Node, frame: Frame, name: str, flags: Flags | Mapping[str, bool] | None) -> tuple[Trace, float]:
    start = perf_counter()
    recorded = trace(node, frame, flags=flags, backend=name)
    return recorded, perf_counter() - start


def _step_times(recorded: Trace) -> dict[str, float]:
    times: dict[str, float] = {}
    for event in recorded.leaves():
        if not event.skipped:
            path = " / ".join(event.path)
            times[path] = times.get(path, 0.0) + event.seconds
    return times


def _fallbacks(recorded: Trace) -> dict[str, int]:
    counts: dict[str, int] = {}
    for event in recorded.leaves():
        path = " / ".join(event.path)
        counts[path] = counts.get(path, 0) + len(event.transfers)
    return counts
