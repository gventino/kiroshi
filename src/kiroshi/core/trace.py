"""`Trace`: a hierarchical record of what ran, with each node's output frame and duration."""

from __future__ import annotations

from collections.abc import Iterator
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Lock

from kiroshi.backend import Transfer
from kiroshi.core.frame import Frame
from kiroshi.core.runtime import Path


@dataclass(frozen=True, slots=True)
class TraceEvent:
    """One node execution: its `input` and `frame` (output; the input itself if it was skipped).

    `transfers` are the operations that ran on the CPU during a run on another backend, inside this node.
    """

    path: Path
    frame: Frame
    input: Frame
    seconds: float = 0.0
    skipped: bool = False
    children: tuple[TraceEvent, ...] = ()
    transfers: tuple[Transfer, ...] = ()

    @property
    def name(self) -> str:
        return self.path[-1]

    def walk(self) -> Iterator[TraceEvent]:
        """This event and all its descendants, in execution order."""
        yield self
        for child in self.children:
            yield from child.walk()


@dataclass(frozen=True, slots=True)
class _Open:
    input: Frame
    children: list[TraceEvent] = field(default_factory=list[TraceEvent])
    transfers: list[Transfer] = field(default_factory=list[Transfer])


class Trace:
    """Observer that builds the execution tree. Safe with parallel branches: each branch runs in its own context."""

    def __init__(self) -> None:
        self.roots: list[TraceEvent] = []
        self._lock = Lock()
        # Each open node keeps its input and a list collecting the children that finish inside it.
        self._open: ContextVar[tuple[_Open, ...]] = ContextVar(f"trace_{id(self)}", default=())

    def on_enter(self, path: Path, frame: Frame) -> None:
        self._open.set((*self._open.get(), _Open(frame)))

    def on_transfers(self, path: Path, transfers: tuple[Transfer, ...]) -> None:
        self._open.get()[-1].transfers.extend(transfers)

    def on_exit(self, path: Path, frame: Frame, seconds: float) -> None:
        *outer, node = self._open.get()
        self._open.set(tuple(outer))
        children, transfers = tuple(node.children), tuple(node.transfers)
        self._add(TraceEvent(path, frame, node.input, seconds, children=children, transfers=transfers))

    def on_skip(self, path: Path, frame: Frame) -> None:
        self._add(TraceEvent(path, frame, frame, skipped=True))

    def _add(self, event: TraceEvent) -> None:
        open_nodes = self._open.get()
        with self._lock:
            (open_nodes[-1].children if open_nodes else self.roots).append(event)

    def __getstate__(self) -> dict[str, list[TraceEvent]]:
        # the lock and the context variable only matter while recording; a finished trace pickles its events
        return {"roots": self.roots}

    def __setstate__(self, state: dict[str, list[TraceEvent]]) -> None:
        self.__init__()
        self.roots = state["roots"]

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

    def transfers(self) -> list[Transfer]:
        """Every host fallback of the run, in execution order (empty on the NumPy backend)."""
        return [transfer for event in self.leaves() for transfer in event.transfers]
