"""Run settings and the single place where a node is executed (flags, observers, timing, validation)."""

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from kiroshi.core.flags import Flags
from kiroshi.core.frame import Frame
from kiroshi.core.node import Node
from kiroshi.exec import Executor, Serial

type Path = tuple[str, ...]


@runtime_checkable
class Observer(Protocol):
    """Receives every node execution. Must be thread-safe if used with a parallel executor."""

    def on_enter(self, path: Path, frame: Frame) -> None: ...

    def on_exit(self, path: Path, frame: Frame, seconds: float) -> None: ...

    def on_skip(self, path: Path, frame: Frame) -> None: ...


class RunContext(BaseModel):
    """Settings of a run: flags, observers, executor for parallel branches, and output validation."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    flags: Flags = Field(default_factory=Flags)
    observers: tuple[Observer, ...] = ()
    executor: Executor = Field(default_factory=Serial)
    validate_frames: bool = False


_DEFAULT_CONTEXT = RunContext()
_context: ContextVar[RunContext | None] = ContextVar("kiroshi_run_context", default=None)
_path: ContextVar[Path] = ContextVar("kiroshi_path", default=())


def current() -> RunContext:
    return _context.get() or _DEFAULT_CONTEXT


def current_path() -> Path:
    return _path.get()


@contextmanager
def context(
    *,
    flags: Flags | None = None,
    observers: Sequence[Observer] = (),
    executor: Executor | None = None,
    validate_frames: bool | None = None,
) -> Generator[RunContext]:
    """Applies run settings to everything executed inside the block. Observers add to the enclosing ones."""
    base = current()
    settings = RunContext(
        flags=base.flags.merged(flags),
        observers=(*base.observers, *observers),
        executor=executor or base.executor,
        validate_frames=base.validate_frames if validate_frames is None else validate_frames,
    )
    token = _context.set(settings)
    try:
        yield settings
    finally:
        _context.reset(token)


def execute(node: Node, frame: Frame, name: str | None = None) -> Frame:
    """Runs `node` as a child of the current path: honours its flag, notifies observers and times it."""
    settings = current()
    path = (*current_path(), name or node.name)
    if node.flag is not None and not settings.flags.is_on(node.flag):
        _notify_skip(settings, path, frame)
        return frame
    token = _path.set(path)
    try:
        return _timed(settings, node, frame, path)
    finally:
        _path.reset(token)


def _timed(settings: RunContext, node: Node, frame: Frame, path: Path) -> Frame:
    for observer in settings.observers:
        observer.on_enter(path, frame)
    start = perf_counter()
    result = node(frame)
    seconds = perf_counter() - start
    if settings.validate_frames:
        result = result.validated()
    for observer in settings.observers:
        observer.on_exit(path, result, seconds)
    return result


def _notify_skip(settings: RunContext, path: Path, frame: Frame) -> None:
    for observer in settings.observers:
        observer.on_skip(path, frame)
