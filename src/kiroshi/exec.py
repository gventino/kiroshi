"""Executors: how independent tasks (parallel branches, batch items) are run."""

from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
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
