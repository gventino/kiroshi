"""Entry points: run a node, trace it."""

from collections.abc import Mapping, Sequence

from kiroshi.core.flags import Flags
from kiroshi.core.frame import Frame
from kiroshi.core.node import Node
from kiroshi.core.runtime import Observer, context, execute
from kiroshi.core.trace import Trace
from kiroshi.exec import Executor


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


def _as_flags(flags: Flags | Mapping[str, bool] | None) -> Flags | None:
    if flags is None or isinstance(flags, Flags):
        return flags
    return Flags(enabled=dict(flags))
