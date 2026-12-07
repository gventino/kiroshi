"""`Trace`: a hierarchical record of what ran, with each node's output frame and duration."""

from collections.abc import Iterator
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Lock

from kiroshi.core.frame import Frame
from kiroshi.core.runtime import Path


@dataclass(frozen=True, slots=True)
class TraceEvent:
    """One node execution. `frame` is the node's output (its input, if it was skipped)."""

    path: Path
    frame: Frame
    seconds: float = 0.0
    skipped: bool = False
    children: tuple[TraceEvent, ...] = ()

    @property
    def name(self) -> str:
        return self.path[-1]

    def walk(self) -> Iterator[TraceEvent]:
        """This event and all its descendants, in execution order."""
        yield self
        for child in self.children:
            yield from child.walk()


class Trace:
    """Observer that builds the execution tree. Safe with parallel branches: each branch runs in its own context."""

    def __init__(self) -> None:
        self.roots: list[TraceEvent] = []
        self._lock = Lock()
        # Each open node has its own list collecting the children that finish inside it.
        self._open: ContextVar[tuple[list[TraceEvent], ...]] = ContextVar(f"trace_{id(self)}", default=())

    def on_enter(self, path: Path, frame: Frame) -> None:
        self._open.set((*self._open.get(), []))

    def on_exit(self, path: Path, frame: Frame, seconds: float) -> None:
        *outer, children = self._open.get()
        self._open.set(tuple(outer))
        self._add(TraceEvent(path, frame, seconds, children=tuple(children)))

    def on_skip(self, path: Path, frame: Frame) -> None:
        self._add(TraceEvent(path, frame, skipped=True))

    def _add(self, event: TraceEvent) -> None:
        open_nodes = self._open.get()
        with self._lock:
            (open_nodes[-1] if open_nodes else self.roots).append(event)

    def flat(self) -> list[TraceEvent]:
        """Every event in execution order (parents before their children)."""
        return [event for root in self.roots for event in root.walk()]

    def tree(self) -> TraceEvent:
        """The root event of a single run."""
        if len(self.roots) != 1:
            raise ValueError(f"trace has {len(self.roots)} roots; use .roots")
        return self.roots[0]

    def leaves(self) -> list[TraceEvent]:
        """The events of plain steps (no children), in execution order."""
        return [event for event in self.flat() if not event.children]
