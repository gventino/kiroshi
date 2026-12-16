"""Bridges between kiroshi objects and pandas DataFrames, in both directions."""

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from kiroshi import io
from kiroshi.core.frame import Frame
from kiroshi.core.inspect import flags_of
from kiroshi.core.merge import changes
from kiroshi.core.node import Node
from kiroshi.core.trace import Trace, TraceEvent
from kiroshi.data import Sample

ID = "id"


def of_results(results: Iterable[Sample], meta: Sequence[str] | None = None) -> pd.DataFrame:
    """One row per sample (indexed by id) with its `meta` values: the given keys, or every key found."""
    items = list(results)
    keys = list(meta) if meta is not None else _meta_keys(items)
    rows = [{ID: item.id, **{key: item.frame.meta.get(key) for key in keys}} for item in items]
    return pd.DataFrame(rows, columns=[ID, *keys]).set_index(ID)


def _meta_keys(items: Sequence[Sample]) -> list[str]:
    """Every meta key, in order of first appearance."""
    return list(dict.fromkeys(key for item in items for key in item.frame.meta))


def of_trace(trace: Trace) -> pd.DataFrame:
    """One row per executed node: path, depth, seconds, skipped, the fields each plain step wrote, and how many
    operations fell back to the CPU in it (`transfers`, always 0 on the NumPy backend). As for `seconds`, the row
    of a pipeline or block includes its steps: add up the rows where `step` is true to count a run's fallbacks."""
    return pd.DataFrame([_event_row(event) for event in trace.flat()])


def _event_row(event: TraceEvent) -> dict[str, Any]:
    written = "" if event.children else ", ".join(changes(event.input, event.frame))
    return {
        "path": " / ".join(event.path),
        "name": event.name,
        "depth": len(event.path) - 1,
        "seconds": event.seconds,
        "skipped": event.skipped,
        "step": not event.children,
        "writes": written,
        "transfers": len(event.transfers),
    }


def step_times(traces: Iterable[Trace]) -> pd.DataFrame:
    """Time spent in each plain step over many traces, slowest first (calls, total, mean and share)."""
    events = pd.concat([of_trace(trace) for trace in traces], ignore_index=True)
    executed = events[events["step"] & ~events["skipped"]]
    grouped = executed.groupby("path")["seconds"].agg(["count", "sum", "mean"])
    grouped.columns = ["calls", "total", "mean"]
    grouped["share"] = grouped["total"] / grouped["total"].sum()
    return grouped.sort_values(by="total", ascending=False)


def of_dataset(samples: Iterable[Sample]) -> pd.DataFrame:
    """One row per sample: image size and channels, whether it has a reference, its extras and meta keys."""
    return pd.DataFrame([_sample_row(sample) for sample in samples]).set_index(ID)


def _sample_row(sample: Sample) -> dict[str, Any]:
    frame = sample.frame
    return {
        ID: sample.id,
        "height": frame.image.shape[0],
        "width": frame.image.shape[1],
        "channels": frame.image.shape[2] if frame.image.ndim == 3 else 1,
        "reference": frame.reference is not None,
        "extras": ", ".join(frame.extras),
        "meta": ", ".join(frame.meta),
    }


def of_flags(node: Node) -> pd.DataFrame:
    """One row per (flag, node it switches)."""
    rows = [{"flag": flag, "path": " / ".join(path)} for flag, paths in flags_of(node).items() for path in paths]
    return pd.DataFrame(rows, columns=["flag", "path"])


def samples(table: pd.DataFrame, image: str, reference: str | None = None) -> list[Sample]:
    """Samples from a table of file paths (the index gives the ids), e.g. after filtering a DataFrame."""
    images = [str(path) for path in table[image]]
    references = _column(table, reference, len(images))
    ids = [str(index) for index in table.index]
    return [_sample(*row) for row in zip(ids, images, references, strict=True)]


def _column(table: pd.DataFrame, name: str | None, length: int) -> list[str | None]:
    return [str(path) for path in table[name]] if name is not None else [None] * length


def _sample(identifier: str, image: str, reference: str | None) -> Sample:
    mask = io.read_mask(Path(reference)) if reference is not None else None
    return Sample(id=identifier, frame=Frame(image=io.read(Path(image)), reference=mask))
