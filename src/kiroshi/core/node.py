"""Protocols shared by every pipeline building block."""

from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from kiroshi.core.frame import Frame


@runtime_checkable
class Node(Protocol):
    """Anything that turns a frame into a new frame: steps, machines and parallel branches.

    `flag` names the feature flag that switches the node off (`None`: always runs).
    """

    @property
    def name(self) -> str: ...

    @property
    def flag(self) -> str | None: ...

    def __call__(self, frame: Frame) -> Frame: ...


@runtime_checkable
class Composite(Protocol):
    """A node made of other nodes, keyed by the name they have inside it."""

    @property
    def children(self) -> Mapping[str, Node]: ...
