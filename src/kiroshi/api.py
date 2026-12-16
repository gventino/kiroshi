"""Entry points: run a node, trace it, run it over a dataset."""

from collections.abc import Iterable, Mapping, Sequence
from functools import partial

from kiroshi.cache import Cache
from kiroshi.core.flags import Flags
from kiroshi.core.frame import Frame
from kiroshi.core.node import Node
from kiroshi.core.runtime import Observer, context, current, execute_root
from kiroshi.core.trace import Trace
from kiroshi.core.wiring import check
from kiroshi.data import Sample
from kiroshi.exec import Executor, Serial
from kiroshi.progress import progress_line


def run(
    node: Node,
    frame: Frame,
    *,
    flags: Flags | Mapping[str, bool] | None = None,
    observers: Sequence[Observer] = (),
    executor: Executor | None = None,
    backend: str | None = None,
) -> Frame:
    """Runs `node` on `frame` with these settings, on top of any enclosing `ko.context`.

    With `backend="cupy"` the frame moves to the GPU once, every step runs there (operations without a GPU
    implementation run on the CPU and are recorded in the trace), and the result comes back to the host.
    To re-run the `Frame` validators on every node output while debugging, wrap the call in
    `with ko.context(validate_frames=True):`.
    """
    with context(flags=_as_flags(flags), observers=observers, executor=executor, backend=backend) as settings:
        check(node, frame, settings.flags)
        return execute_root(node, frame)


def trace(
    node: Node,
    frame: Frame,
    *,
    flags: Flags | Mapping[str, bool] | None = None,
    executor: Executor | None = None,
    backend: str | None = None,
) -> Trace:
    """Runs `node` and returns the full execution tree (including steps inside nested machines).

    With a `backend` other than NumPy, the events' frames stay on that device and each event lists the
    operations that fell back to the CPU in `transfers`.
    """
    recorder = Trace()
    run(node, frame, flags=flags, observers=[recorder], executor=executor, backend=backend)
    return recorder


def run_batch(
    node: Node,
    samples: Iterable[Sample],
    *,
    flags: Flags | Mapping[str, bool] | None = None,
    executor: Executor | None = None,
    cache: Cache | None = None,
    progress: bool = False,
    backend: str | None = None,
) -> list[Sample]:
    """Runs `node` on every sample (in order) with `executor` (default: serial).

    The pipeline's wiring is checked once against the first sample (`ko.check`). Flags, cache and backend are
    passed to each task explicitly, so they also work with `ko.exec.Process`; a `MemoryCache` is per process,
    use a `DiskCache` to share results between processes or runs. `progress=True` prints a progress line.
    """
    items, settings = list(samples), _as_flags(flags)
    if items:
        check(node, items[0].frame, current().flags.merged(settings))
    task = partial(_run_sample, node, settings, cache, _backend(backend))
    return (executor or Serial()).map(task, items, progress_line(len(items), node.name, progress))


def trace_batch(
    node: Node,
    samples: Iterable[Sample],
    *,
    flags: Flags | Mapping[str, bool] | None = None,
    executor: Executor | None = None,
    progress: bool = False,
    backend: str | None = None,
) -> list[Trace]:
    """One trace per sample, also from worker processes (`ko.tables.step_times` summarises them).

    `backend` (default: the enclosing context's) is passed to each task explicitly, as `run_batch` does.
    """
    items = list(samples)
    task = partial(_trace_sample, node, _as_flags(flags), _backend(backend))
    return (executor or Serial()).map(task, items, progress_line(len(items), node.name, progress))


def _run_sample(node: Node, flags: Flags | None, cache: Cache | None, backend: str, sample: Sample) -> Sample:
    with context(flags=flags, cache=cache, backend=backend):
        return sample.model_copy(update={"frame": execute_root(node, sample.frame)})


def _trace_sample(node: Node, flags: Flags | None, backend: str, sample: Sample) -> Trace:
    return trace(node, sample.frame, flags=flags, backend=backend)


def _backend(name: str | None) -> str:
    """The backend for batch tasks: the given one, or the enclosing context's (resolved now, for processes)."""
    with context(backend=name) as settings:
        return settings.backend


def _as_flags(flags: Flags | Mapping[str, bool] | None) -> Flags | None:
    if flags is None or isinstance(flags, Flags):
        return flags
    return Flags(enabled=dict(flags))
