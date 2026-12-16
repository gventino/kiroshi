"""Executors: how independent tasks (parallel branches, batch items) are run."""

from collections.abc import Callable, Iterable
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from contextvars import copy_context
from multiprocessing import get_all_start_methods, get_context
from typing import Protocol, runtime_checkable

START_METHOD = "forkserver" if "forkserver" in get_all_start_methods() else "spawn"
"""How `Process` starts its workers: never `fork`, which can deadlock a process that runs threads."""

type Done = Callable[[], None] | None
"""Called once after each finished task (progress reporting)."""


@runtime_checkable
class Executor(Protocol):
    """Runs `fn` on every item and returns the results in input order; `on_done` is called after each item."""

    def map[T, R](self, fn: Callable[[T], R], items: Iterable[T], on_done: Done = None) -> list[R]: ...


class Serial:
    """Runs the tasks one after the other, in the calling thread. The default; easiest to debug."""

    def map[T, R](self, fn: Callable[[T], R], items: Iterable[T], on_done: Done = None) -> list[R]:
        results: list[R] = []
        for item in items:
            results.append(fn(item))
            _notify(on_done)
        return results

    def __repr__(self) -> str:
        return "Serial()"


class Thread:
    """Runs the tasks in a thread pool. OpenCV and most NumPy routines release the GIL.

    Each task runs in a copy of the caller's context, so the run settings (flags, observers) follow it.
    """

    def __init__(self, workers: int | None = None) -> None:
        self.workers = workers

    def map[T, R](self, fn: Callable[[T], R], items: Iterable[T], on_done: Done = None) -> list[R]:
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return _collect([pool.submit(copy_context().run, fn, item) for item in items], on_done)

    def __repr__(self) -> str:
        return f"Thread(workers={self.workers})"


class Process:
    """Runs the tasks in worker processes: true parallelism for pure-Python work.

    Tasks and results are pickled, so nodes must be importable (no lambdas or nested functions), and
    run settings do not cross the process boundary: `ko.run_batch` passes flags and cache explicitly.
    Workers start with `forkserver` where the platform has it (Linux, macOS) and `spawn` elsewhere (Windows).
    """

    def __init__(self, workers: int | None = None) -> None:
        self.workers = workers

    def map[T, R](self, fn: Callable[[T], R], items: Iterable[T], on_done: Done = None) -> list[R]:
        # forkserver on every Python (3.14 made it the Linux default): forking a threaded process can deadlock
        with ProcessPoolExecutor(max_workers=self.workers, mp_context=get_context(START_METHOD)) as pool:
            return _collect([pool.submit(fn, item) for item in items], on_done)

    def __repr__(self) -> str:
        return f"Process(workers={self.workers})"


def _notify(on_done: Done) -> None:
    if on_done is not None:
        on_done()


def _collect[R](futures: list[Future[R]], on_done: Done) -> list[R]:
    """Results in submission order; `on_done` runs as each task finishes (in whatever order)."""
    for future in futures:
        future.add_done_callback(lambda _: _notify(on_done))
    return [future.result() for future in futures]
