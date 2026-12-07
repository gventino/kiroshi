"""`Machine`: a declarative, validated finite state machine whose states are nodes."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from itertools import pairwise
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from kiroshi.core.frame import Frame
from kiroshi.core.node import Node
from kiroshi.core.runtime import execute
from kiroshi.errors import InvalidMachineError, NoTransitionError, StepLimitError

type Guard = Callable[[Frame], bool]

DEFAULT_STEP_LIMIT = 10_000


class Transition(BaseModel):
    """Edge from `source` to `target`, taken when `when(frame)` holds (or always, without a guard)."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    source: str
    target: str
    when: Guard | None = None

    def __init__(self, source: str, target: str, when: Guard | None = None, **data: Any) -> None:
        super().__init__(source=source, target=target, when=when, **data)

    def holds(self, frame: Frame) -> bool:
        return self.when is None or self.when(frame)

    @property
    def label(self) -> str:
        """Guard description for diagrams: the guard's name, or `when` for lambdas."""
        if self.when is None:
            return ""
        name = getattr(self.when, "__name__", "when")
        return "when" if name == "<lambda>" else name


class Machine(BaseModel):
    """States are nodes keyed by name; the first transition whose guard holds is taken.

    Built in one call and validated on construction: unknown states, unreachable states, states that can
    never reach a final state and guards shadowed by an unconditional transition raise `InvalidMachineError`.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    name: str
    nodes: dict[str, Node]
    transitions: Sequence[Transition] = ()
    initial: str
    finals: AbstractSet[str]
    flag: str | None = None
    step_limit: int = Field(default=DEFAULT_STEP_LIMIT, gt=0)

    @field_validator("transitions", mode="after")
    @classmethod
    def _as_tuple(cls, transitions: Sequence[Transition]) -> tuple[Transition, ...]:
        return tuple(transitions)

    @field_validator("finals", mode="after")
    @classmethod
    def _as_frozenset(cls, finals: AbstractSet[str]) -> frozenset[str]:
        return frozenset(finals)

    @model_validator(mode="after")
    def _check_structure(self) -> Self:
        problems = [*_unknown_states(self), *_unreachable(self), *_dead_ends(self), *_shadowed(self)]
        if problems:
            raise InvalidMachineError(f"machine {self.name!r}: " + "; ".join(problems))
        return self

    @property
    def children(self) -> Mapping[str, Node]:
        return self.nodes

    def outgoing(self, state: str) -> list[Transition]:
        return [transition for transition in self.transitions if transition.source == state]

    def __call__(self, frame: Frame) -> Frame:
        state = self.initial
        for _ in range(self.step_limit):
            frame = execute(self.nodes[state], frame, name=state)
            if state in self.finals:
                return frame
            state = self._next(state, frame)
        raise StepLimitError(f"machine {self.name!r} ran more than {self.step_limit} steps")

    def _next(self, state: str, frame: Frame) -> str:
        for transition in self.outgoing(state):
            if transition.holds(frame):
                return transition.target
        raise NoTransitionError(f"machine {self.name!r}: no transition holds from {state!r}")

    def __repr__(self) -> str:
        return f"Machine({self.name!r}, states={list(self.nodes)})"


def linear(nodes: Sequence[Node], name: str = "pipeline", flag: str | None = None) -> Machine:
    """Machine that runs `nodes` in order. Repeated node names get a numeric suffix (`closing_2`)."""
    if not nodes:
        raise InvalidMachineError(f"pipeline {name!r} has no nodes")
    keys = _unique_names(node.name for node in nodes)
    transitions = tuple(Transition(a, b) for a, b in pairwise(keys))
    return Machine(
        name=name,
        nodes=dict(zip(keys, nodes, strict=True)),
        transitions=transitions,
        initial=keys[0],
        finals=frozenset({keys[-1]}),
        flag=flag,
    )


class Pipeline:
    """Shortcuts for the most common machines."""

    linear = staticmethod(linear)


def replace_node(machine: Machine, state: str, node: Node) -> Machine:
    """Same machine with one state's node swapped (the structure is validated again)."""
    if state not in machine.nodes:
        raise KeyError(f"machine {machine.name!r} has no state {state!r}")
    return Machine.model_validate({**dict(machine), "nodes": {**machine.nodes, state: node}})


def _unique_names(names: Iterable[str]) -> list[str]:
    seen: dict[str, int] = {}
    result: list[str] = []
    for name in names:
        seen[name] = seen.get(name, 0) + 1
        result.append(name if seen[name] == 1 else f"{name}_{seen[name]}")
    return result


# ---------------------------------------------------------------------------- structural checks
def _unknown_states(machine: Machine) -> list[str]:
    referenced = {machine.initial, *machine.finals}
    referenced |= {name for t in machine.transitions for name in (t.source, t.target)}
    unknown = sorted(referenced - machine.nodes.keys())
    return [f"unknown states {unknown}"] if unknown else []


def _reachable(start: Iterable[str], edges: Iterable[tuple[str, str]]) -> set[str]:
    adjacency: dict[str, set[str]] = {}
    for a, b in edges:
        adjacency.setdefault(a, set()).add(b)
    seen, frontier = set(start), list(start)
    while frontier:
        new = adjacency.get(frontier.pop(), set()) - seen
        seen |= new
        frontier.extend(new)
    return seen


def _forward_edges(machine: Machine) -> list[tuple[str, str]]:
    # transitions leaving a final state are never followed
    return [(t.source, t.target) for t in machine.transitions if t.source not in machine.finals]


def _unreachable(machine: Machine) -> list[str]:
    missing = sorted(machine.nodes.keys() - _reachable([machine.initial], _forward_edges(machine)))
    return [f"unreachable states {missing}"] if missing else []


def _dead_ends(machine: Machine) -> list[str]:
    backward = [(b, a) for a, b in _forward_edges(machine)]
    stuck = sorted(machine.nodes.keys() - _reachable(machine.finals, backward))
    return [f"states that never reach a final state {stuck}"] if stuck else []


def _shadowed(machine: Machine) -> list[str]:
    return [
        f"transitions from {state!r} after an unconditional one are never taken"
        for state in machine.nodes
        if _has_shadowed_guard(machine.outgoing(state))
    ]


def _has_shadowed_guard(outgoing: list[Transition]) -> bool:
    unconditional = [i for i, transition in enumerate(outgoing) if transition.when is None]
    return bool(unconditional) and unconditional[0] < len(outgoing) - 1
