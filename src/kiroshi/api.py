"""Entry points: run a node, trace it, run it over a dataset."""

from collections.abc import Iterable, Mapping, Sequence
from functools import partial

from kiroshi.cache import Cache
from kiroshi.core.flags import Flags
from kiroshi.core.frame import Frame
from kiroshi.core.node import Node
from kiroshi.core.runtime import Observer, context, execute
from kiroshi.core.trace import Trace
from kiroshi.data import Sample
from kiroshi.exec import Executor, Serial


def run(
    node: Node,
    frame: Frame,
    *,
    flags: Flags | Mapping[str, bool] | None = None,
    observers: Sequence[Observer] = (),
    executor: Executor | None = None,
) -> Frame:
    """Runs `node` on `frame` with these settings, on top of any enclosing `ko.context`.

    To re-run the `Frame` validators on every node output while debugging, wrap the call in
    `with ko.context(validate_frames=True):`.
    """
    with context(flags=_as_flags(flags), observers=observers, executor=executor):
        return execute(node, frame)


def trace(
    node: Node,
    frame: Frame,
    *,
    flags: Flags | Mapping[str, bool] | None = None,
    executor: Executor | None = None,
) -> Trace:
    """Runs `node` and returns the full execution tree (including steps inside nested machines)."""
    recorder = Trace()
    run(node, frame, flags=flags, observers=[recorder], executor=executor)
    return recorder


def run_batch(
    node: Node,
    samples: Iterable[Sample],
    *,
    flags: Flags | Mapping[str, bool] | None = None,
    executor: Executor | None = None,
    cache: Cache | None = None,
) -> list[Sample]:
    """Runs `node` on every sample (in order) with `executor` (default: serial).

    Flags and cache are passed to each task explicitly, so they also work with `ko.exec.Process`.
    A `MemoryCache` is per process; use a `DiskCache` to share results between processes or runs.
    """
    task = partial(_run_sample, node, _as_flags(flags), cache)
    return (executor or Serial()).map(task, list(samples))


def _run_sample(node: Node, flags: Flags | None, cache: Cache | None, sample: Sample) -> Sample:
    with context(flags=flags, cache=cache):
        return sample.model_copy(update={"frame": execute(node, sample.frame)})


def _as_flags(flags: Flags | Mapping[str, bool] | None) -> Flags | None:
    if flags is None or isinstance(flags, Flags):
        return flags
    return Flags(enabled=dict(flags))
