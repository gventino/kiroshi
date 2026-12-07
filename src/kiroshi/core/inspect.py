"""Looking inside composed nodes: flags and diagrams."""

from collections.abc import Iterator
from itertools import count

from kiroshi.core.machine import Machine, Transition
from kiroshi.core.node import Composite, Node
from kiroshi.core.runtime import Path

_INDENT = "    "


def walk(node: Node, path: Path = ()) -> Iterator[tuple[Path, Node]]:
    """Every node inside `node` (itself included) with its path, depth first."""
    here = path or (node.name,)
    yield here, node
    for name, child in _children(node).items():
        yield from walk(child, (*here, name))


def flags_of(node: Node) -> dict[str, list[Path]]:
    """Each flag used inside `node` and the paths of the nodes it switches."""
    found: dict[str, list[Path]] = {}
    for path, child in walk(node):
        if child.flag is not None:
            found.setdefault(child.flag, []).append(path)
    return found


def to_mermaid(node: Node, deep: bool = True) -> str:
    """`stateDiagram-v2` of a machine; with `deep`, nested machines and parallel blocks are drawn inside."""
    return "\n".join(["stateDiagram-v2", *_Diagram(deep).body(node, _INDENT)])


def _children(node: Node) -> dict[str, Node]:
    return dict(node.children) if isinstance(node, Composite) else {}


class _Diagram:
    def __init__(self, deep: bool) -> None:
        self.deep = deep
        self._ids = (f"s{i}" for i in count())

    def body(self, node: Node, indent: str) -> list[str]:
        if isinstance(node, Machine):
            return self.machine(node, indent)
        return self.regions(_children(node), indent)

    def regions(self, branches: dict[str, Node], indent: str) -> list[str]:
        """Parallel branches as concurrent regions (separated by `--`), each drawn in full."""
        drawn = [self.state(name, child, next(self._ids), indent) for name, child in branches.items()]
        return [line for i, lines in enumerate(drawn) for line in [*([f"{indent}--"] if i else []), *lines]]

    def machine(self, machine: Machine, indent: str) -> list[str]:
        ids = {name: next(self._ids) for name in machine.nodes}
        states = [self.state(name, child, ids[name], indent) for name, child in machine.nodes.items()]
        return [line for lines in states for line in lines] + _edges(machine, ids, indent)

    def state(self, name: str, child: Node, state_id: str, indent: str) -> list[str]:
        label = f'{indent}state "{name}" as {state_id}'
        if not (self.deep and _children(child)):
            return [label]
        return [f"{label} {{", *self.body(child, indent + _INDENT), f"{indent}}}"]


def _edges(machine: Machine, ids: dict[str, str], indent: str) -> list[str]:
    start = [f"{indent}[*] --> {ids[machine.initial]}"]
    moves = [_edge(transition, ids, indent) for transition in machine.transitions]
    ends = [f"{indent}{ids[name]} --> [*]" for name in sorted(machine.finals)]
    return start + moves + ends


def _edge(transition: Transition, ids: dict[str, str], indent: str) -> str:
    label = f": {transition.label}" if transition.label else ""
    return f"{indent}{ids[transition.source]} --> {ids[transition.target]}{label}"
