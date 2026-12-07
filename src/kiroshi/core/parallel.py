"""`Parallel`: branches that read the same frame and are merged into one."""

from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict

from kiroshi.core.frame import Frame
from kiroshi.core.merge import Merge, strict
from kiroshi.core.node import Node
from kiroshi.core.runtime import current, execute


class Parallel(BaseModel):
    """Runs every branch on the same input (with the run's executor) and merges the outputs.

    The default merge (`strict`) fails if two branches write the same field or key.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    branches: dict[str, Node]
    name: str = "parallel"
    merge: Merge = strict
    flag: str | None = None

    def __init__(
        self, branches: Mapping[str, Node], /, *, name: str = "parallel", merge: Merge = strict, flag: str | None = None
    ) -> None:
        super().__init__(branches=dict(branches), name=name, merge=merge, flag=flag)

    @property
    def children(self) -> Mapping[str, Node]:
        return self.branches

    def __call__(self, frame: Frame) -> Frame:
        names = list(self.branches)
        outputs = current().executor.map(lambda branch: execute(self.branches[branch], frame, name=branch), names)
        return self.merge(frame, dict(zip(names, outputs, strict=True)))

    def __repr__(self) -> str:
        return f"Parallel({self.name!r}, branches={list(self.branches)})"
