"""Run settings and the single place where a node is executed (flags, observers, timing, validation, backend)."""

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from kiroshi import backend as backends  # the module; `backend` is the setting below
from kiroshi.backend import Transfer, recording
from kiroshi.cache import Cache, fingerprint, key_of, remember, step_key
from kiroshi.core.flags import Flags
from kiroshi.core.frame import Frame, freeze
from kiroshi.core.node import Node
from kiroshi.errors import KiroshiError, StepError
from kiroshi.exec import Executor, Serial

type Path = tuple[str, ...]


@runtime_checkable
class Observer(Protocol):
    """Receives every node execution. Must be thread-safe if used with a parallel executor."""

    def on_enter(self, path: Path, frame: Frame) -> None: ...

    def on_exit(self, path: Path, frame: Frame, seconds: float) -> None: ...

    def on_skip(self, path: Path, frame: Frame) -> None: ...


@runtime_checkable
class TransferObserver(Protocol):
    """An observer that also wants the host fallbacks of each node (called before its `on_exit`)."""

    def on_transfers(self, path: Path, transfers: tuple[Transfer, ...]) -> None: ...


class RunContext(BaseModel):
    """Settings of a run: flags, observers, executor for parallel branches, output validation and backend."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    flags: Flags = Field(default_factory=Flags)
    observers: tuple[Observer, ...] = ()
    executor: Executor = Field(default_factory=Serial)
    validate_frames: bool = False
    cache: Cache | None = None
    backend: str = backends.NUMPY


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
    cache: Cache | None = None,
    backend: str | None = None,
) -> Generator[RunContext]:
    """Applies run settings to everything executed inside the block. Observers add to the enclosing ones.

    `backend` (`"numpy"` or `"cupy"`) is where runs keep their frames; `BackendUnavailableError` is raised
    right away if it cannot run on this machine.
    """
    base = current()
    settings = RunContext(
        flags=base.flags.merged(flags),
        observers=(*base.observers, *observers),
        executor=executor if executor is not None else base.executor,
        validate_frames=base.validate_frames if validate_frames is None else validate_frames,
        cache=cache if cache is not None else base.cache,
        backend=_checked(backend) if backend is not None else base.backend,
    )
    token = _context.set(settings)
    try:
        yield settings
    finally:
        _context.reset(token)


def _checked(name: str) -> str:
    return backends.get(name).name


def execute_root(node: Node, frame: Frame) -> Frame:
    """Runs `node` as a whole run: the frame moves to the context's backend once and the result comes back."""
    return execute(node, frame.to(current().backend)).to(backends.NUMPY)


def execute(node: Node, frame: Frame, name: str | None = None) -> Frame:
    """Runs `node` as a child of the current path: honours its flag, notifies observers and times it."""
    settings = current()
    path = (*current_path(), name or node.name)
    if node.flag is not None and not settings.flags.is_on(node.flag):
        _notify_skip(settings, path, frame)
        return frame
    token = _path.set(path)
    try:
        return _guarded(settings, node, frame, path)
    finally:
        _path.reset(token)


def _guarded(settings: RunContext, node: Node, frame: Frame, path: Path) -> Frame:
    """Runs the node; a foreign exception becomes a `StepError` that says where and with what input."""
    try:
        return _timed(settings, node, frame, path)
    except KiroshiError:
        raise
    except Exception as error:
        raise _step_error(path, frame, error) from error


def _step_error(path: Path, frame: Frame, error: Exception) -> StepError:
    where = " / ".join(path)
    return StepError(f"step {where!r} failed: {type(error).__name__}: {error}\n  input: {frame.describe()}", path)


def _timed(settings: RunContext, node: Node, frame: Frame, path: Path) -> Frame:
    for observer in settings.observers:
        observer.on_enter(path, frame)
    start = perf_counter()
    with recording() as transfers:
        result = _compute(settings.cache, node, frame)
    if settings.observers:
        backends.of(result.image).synchronize()
    seconds = perf_counter() - start
    freeze(result)
    if settings.validate_frames:
        result = result.validated()
    _notify_exit(settings, path, result, seconds, tuple(transfers))
    return result


def _notify_exit(settings: RunContext, path: Path, frame: Frame, seconds: float, moved: tuple[Transfer, ...]) -> None:
    for observer in settings.observers:
        if moved and isinstance(observer, TransferObserver):
            observer.on_transfers(path, moved)
        observer.on_exit(path, frame, seconds)


def _compute(cache: Cache | None, node: Node, frame: Frame) -> Frame:
    """Runs the node, or reuses its cached output for the same input (only steps with a fingerprint)."""
    step = fingerprint(node) if cache is not None else None
    if cache is None or step is None:
        return node(frame)
    key = step_key(key_of(frame), step)
    result = cache.get(key)
    if result is None:
        result = node(frame)
        cache.put(key, result)
    remember(result, key)
    return result


def _notify_skip(settings: RunContext, path: Path, frame: Frame) -> None:
    for observer in settings.observers:
        observer.on_skip(path, frame)
