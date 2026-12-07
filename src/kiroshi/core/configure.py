"""Changing the parameters of a step deep inside a composed pipeline, without rebuilding it by hand."""

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

from kiroshi.core.machine import Machine
from kiroshi.core.node import Node
from kiroshi.core.parallel import Parallel


@runtime_checkable
class Configurable(Protocol):
    """A node whose parameters can be changed: `@ko.step` steps and `ko.apply` steps."""

    def configure(self, **changes: Any) -> Node: ...


def configure(node: Node, path: str, **changes: Any) -> Node:
    """Copy of `node` where the step at `path` (state names joined by dots, e.g. `refine.closing`) is reconfigured."""
    head, _, rest = path.partition(".")
    child = _child(node, head)
    updated = configure(child, rest, **changes) if rest else _configured(child, path, changes)
    return _with_child(node, head, updated)


def configure_all(node: Node, overrides: Mapping[str, Mapping[str, Any]]) -> Node:
    """Applies `{path: {parameter: value}}` overrides one after the other."""
    for path, changes in overrides.items():
        node = configure(node, path, **changes)
    return node


def _child(node: Node, name: str) -> Node:
    children = node.nodes if isinstance(node, Machine) else node.branches if isinstance(node, Parallel) else {}
    if name not in children:
        raise KeyError(f"{node.name!r} has no child {name!r}; children: {sorted(children)}")
    return children[name]


def _configured(node: Node, path: str, changes: Mapping[str, Any]) -> Node:
    if not isinstance(node, Configurable):
        raise TypeError(f"{path!r} ({type(node).__name__}) has no parameters to configure")
    return node.configure(**changes)


def _with_child(node: Node, name: str, child: Node) -> Node:
    if isinstance(node, Machine):
        return Machine.model_validate({**dict(node), "nodes": {**node.nodes, name: child}})
    if isinstance(node, Parallel):
        return node.model_copy(update={"branches": {**node.branches, name: child}})
    raise TypeError(f"{node.name!r} has no children")
