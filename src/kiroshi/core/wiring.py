"""`ko.check`: verifies, before running, that every step's inputs are written by an earlier step.

Fields are tracked by name (`image`, `mask`, `extras.channel`, `meta.area`, ...). A field is available
after a step that writes it; in a machine, a state's inputs must be available on every path that reaches it
(guarded branches included); parallel branches all see the block's input; a step switched off by a flag
writes nothing. Steps that do not declare what they write (plain `@ko.step` without `writes=`) make the
analysis stop flagging what comes after them, so undeclared steps never cause false alarms.
"""

from collections.abc import Iterable

from kiroshi.core.flags import Flags
from kiroshi.core.frame import Frame
from kiroshi.core.machine import Machine, Transition
from kiroshi.core.merge import namespaced
from kiroshi.core.node import Node
from kiroshi.core.parallel import Parallel
from kiroshi.errors import WiringError

ANY = "*"  # "anything may be available": the analysis has lost track (after an undeclared step)
_FIXED = ("mask", "contour", "reference")
_STABLE_PASSES = 50

type Fields = frozenset[str]


def fields_of(frame: Frame) -> Fields:
    """The fields a frame provides."""
    fixed = {name for name in _FIXED if getattr(frame, name) is not None}
    return frozenset(
        {"image", *fixed, *(f"extras.{key}" for key in frame.extras), *(f"meta.{key}" for key in frame.meta)}
    )


def problems(node: Node, provided: Frame | Iterable[str], flags: Flags | None = None) -> list[str]:
    """Every read of a field that nothing writes before it, as readable messages."""
    available = fields_of(provided) if isinstance(provided, Frame) else frozenset(provided)
    flow = _Flow(flags or Flags())
    flow.node(node, available, (node.name,))
    return list(dict.fromkeys(flow.problems))


def check(node: Node, provided: Frame | Iterable[str], flags: Flags | None = None) -> None:
    """Raises `WiringError` listing every unsatisfied read (see `problems`)."""
    found = problems(node, provided, flags)
    if found:
        raise WiringError(found)


def _meet(a: Fields | None, b: Fields) -> Fields:
    """What is available on both paths (an unknown side keeps everything known on the other one)."""
    if a is None:
        return b
    return a | b if ANY in a or ANY in b else a & b


class _Flow:
    def __init__(self, flags: Flags) -> None:
        self.flags = flags
        self.problems: list[str] = []
        self.quiet = False

    def node(self, node: Node, available: Fields, path: tuple[str, ...]) -> Fields:
        if node.flag is not None and not self.flags.is_on(node.flag):
            return available
        if isinstance(node, Machine):
            return self.machine(node, available, path)
        if isinstance(node, Parallel):
            return self.parallel(node, available, path)
        return self.leaf(node, available, path)

    def leaf(self, node: Node, available: Fields, path: tuple[str, ...]) -> Fields:
        reads: tuple[str, ...] | None = getattr(node, "reads", None)
        writes: tuple[str, ...] | None = getattr(node, "writes", None)
        if reads is not None and not self.quiet:
            self.problems += _missing(reads, available, path)
        return available | frozenset(writes if writes is not None else (ANY,))

    def machine(self, machine: Machine, available: Fields, path: tuple[str, ...]) -> Fields:
        entries = self._entries(machine, available, path)
        # recorded pass, with the stable inputs: each problem is reported once
        outputs = {state: self.node(machine.nodes[state], entry, (*path, state)) for state, entry in entries.items()}
        return _meet_all([outputs[state] for state in machine.finals if state in outputs]) or available

    def _entries(self, machine: Machine, available: Fields, path: tuple[str, ...]) -> dict[str, Fields]:
        """Fields available on entry to each reachable state, iterated until stable (problems not recorded)."""
        entries: dict[str, Fields] = {machine.initial: available}
        self.quiet, quiet = True, self.quiet
        for _ in range(_STABLE_PASSES):
            updated = self._pass(machine, entries, path)
            if updated == entries:
                break
            entries = updated
        self.quiet = quiet
        return entries

    def _pass(self, machine: Machine, entries: dict[str, Fields], path: tuple[str, ...]) -> dict[str, Fields]:
        incoming: dict[str, Fields] = {machine.initial: entries[machine.initial]}
        for transition in _followed(machine, entries):
            output = self.node(machine.nodes[transition.source], entries[transition.source], (*path, transition.source))
            incoming[transition.target] = _meet(incoming.get(transition.target), output)
        return incoming

    def parallel(self, block: Parallel, available: Fields, path: tuple[str, ...]) -> Fields:
        written: set[str] = set()
        for name, branch in block.branches.items():
            new = self.node(branch, available, (*path, name)) - available
            written |= {_renamed(field, name) for field in new} if block.merge is namespaced else new
        return available | written


def _missing(reads: tuple[str, ...], available: Fields, path: tuple[str, ...]) -> list[str]:
    if ANY in available:
        return []
    where = " / ".join(path)
    return [f"{where!r} reads {field!r}, which nothing writes before it" for field in reads if field not in available]


def _followed(machine: Machine, entries: dict[str, Fields]) -> list[Transition]:
    """Transitions out of reached, non-final states (transitions out of final states are never taken)."""
    return [t for t in machine.transitions if t.source in entries and t.source not in machine.finals]


def _meet_all(outputs: list[Fields]) -> Fields | None:
    result: Fields | None = None
    for output in outputs:
        result = _meet(result, output)
    return result


def _renamed(field: str, branch: str) -> str:
    mapping, dot, key = field.partition(".")
    return f"{mapping}.{branch}.{key}" if dot and mapping in {"extras", "meta"} else field
