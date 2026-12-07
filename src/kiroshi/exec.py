"""Executors: how independent tasks (parallel branches, batch items) are run."""

from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextvars import copy_context
from typing import Protocol, runtime_checkable


@runtime_checkable
class Executor(Protocol):
    """Runs `fn` on every item and returns the results in input order."""

    def map[T, R](self, fn: Callable[[T], R], items: Iterable[T]) -> list[R]: ...


class Serial:
    """Runs the tasks one after the other, in the calling thread. The default; easiest to debug."""

    def map[T, R](self, fn: Callable[[T], R], items: Iterable[T]) -> list[R]:
        return [fn(item) for item in items]

    def __repr__(self) -> str:
        return "Serial()"


class Thread:
    """Runs the tasks in a thread pool. OpenCV and most NumPy routines release the GIL.

    Each task runs in a copy of the caller's context, so the run settings (flags, observers) follow it.
    """

    def __init__(self, workers: int | None = None) -> None:
        self.workers = workers

    def map[T, R](self, fn: Callable[[T], R], items: Iterable[T]) -> list[R]:
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = [pool.submit(copy_context().run, fn, item) for item in items]
            return [future.result() for future in futures]

    def __repr__(self) -> str:
        return f"Thread(workers={self.workers})"


class Process:
    """Runs the tasks in worker processes: true parallelism for pure-Python work.

    Tasks and results are pickled, so nodes must be importable (no lambdas or nested functions), and
    run settings do not cross the process boundary: `ko.run_batch` passes flags and cache explicitly.
    """

    def __init__(self, workers: int | None = None, chunksize: int = 1) -> None:
        self.workers = workers
        self.chunksize = chunksize

    def map[T, R](self, fn: Callable[[T], R], items: Iterable[T]) -> list[R]:
        with ProcessPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(fn, items, chunksize=self.chunksize))

    def __repr__(self) -> str:
        return f"Process(workers={self.workers})"
