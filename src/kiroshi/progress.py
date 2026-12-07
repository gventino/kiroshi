"""A minimal progress line for long batches: count, elapsed time and estimated time left."""

import sys
from threading import Lock
from time import perf_counter
from typing import TextIO

_EVERY = 0.2  # seconds between redraws


class Progress:
    """Callable once per finished task (thread-safe); redraws `label: done/total, elapsed, eta` in place."""

    def __init__(self, total: int, label: str = "", stream: TextIO | None = None) -> None:
        self.total, self.label, self.done = total, label, 0
        self.stream = stream or sys.stderr
        self._start = self._drawn = perf_counter()
        self._lock = Lock()

    def __call__(self) -> None:
        with self._lock:
            self.done += 1
            now = perf_counter()
            if now - self._drawn >= _EVERY or self.done == self.total:
                self._drawn = now
                self._draw(now - self._start)

    def _draw(self, elapsed: float) -> None:
        left = elapsed / self.done * (self.total - self.done)
        end = "\n" if self.done == self.total else ""
        self.stream.write(f"\r{self.label}: {self.done}/{self.total}  {elapsed:.1f} s, {left:.1f} s left{end}")
        self.stream.flush()


def progress_line(total: int, label: str, enabled: bool) -> Progress | None:
    """A `Progress` for `total` tasks, or `None` when progress reporting is off."""
    return Progress(total, label) if enabled else None
