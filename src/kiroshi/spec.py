"""`PipelineSpec`: pipelines described in YAML or JSON, and built back into machines.

```yaml
name: segment
steps:
  - {op: ops.color.channel, args: {name: saturation}, into: extras.s}
  - {op: ops.filters.gaussian, args: {sigma: 8}, inputs: [extras.s], flag: smooth}
  - {op: ops.threshold.otsu, inputs: [extras.s], into: mask}
  - name: refine
    steps:
      - {op: ops.morph.closing, args: {size: 9}, inputs: [mask]}
  - parallel: shape                  # branches read the same frame and are merged
    merge: strict                    # strict | last_wins | namespaced
    branches:
      hull: {op: ops.contour.convex_hull, inputs: [contour], into: extras.hull}
      area:
        steps:                       # a branch can be a sub-pipeline (named after the branch)
          - {op: ops.contour.area, inputs: [contour], into: meta.area}
```

`op` is a function in `kiroshi.ops` (`ops.<module>.<function>`), any importable function
(`package.module:function`), or the name of a step registered with `ko.register`.
Guarded machines and custom merge functions stay in code.
"""

from collections.abc import Callable
from importlib import import_module
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from kiroshi.core import merge
from kiroshi.core.apply import Apply, apply
from kiroshi.core.machine import Machine, linear
from kiroshi.core.node import Node
from kiroshi.core.parallel import Parallel
from kiroshi.core.step import FunctionStep

_REGISTRY: dict[str, FunctionStep] = {}
_OPS_PREFIX = "kiroshi.ops."
_DEFAULT_SOURCES = ("image",)
_DEFAULT_NAME = "pipeline"

type MergeName = Literal["strict", "last_wins", "namespaced"]
_MERGES: dict[MergeName, merge.Merge] = {
    "strict": merge.strict,
    "last_wins": merge.last_wins,
    "namespaced": merge.namespaced,
}


def register(step: FunctionStep, name: str | None = None) -> FunctionStep:
    """Makes a `@ko.step` step usable by name in pipeline specs (also works as a decorator)."""
    _REGISTRY[name or step.name] = step
    return step


class StepSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    op: str
    args: dict[str, Any] = Field(default_factory=dict[str, Any])
    inputs: list[str] | None = None
    """Fields passed as positional inputs (default: `image`). Not `on`: YAML reads `on` as a boolean."""
    into: str | None = None
    name: str | None = None
    flag: str | None = None

    def build(self) -> Node:
        if self.op in _REGISTRY:
            return self._registered(_REGISTRY[self.op])
        step = apply(_resolve(self.op), **self.args)
        step = step.on(*self.inputs, into=self.into) if self.inputs else step.on("image", into=self.into)
        return step.named(self.name or step.name).with_flag(self.flag)

    def _registered(self, step: FunctionStep) -> Node:
        configured = step.configure(**self.args) if self.args else step
        return configured.named(self.name or step.name).with_flag(self.flag or step.flag)


class PipelineSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str | None = None
    """Defaults to the branch name inside a `parallel` block, and to `pipeline` elsewhere."""
    flag: str | None = None
    flags: dict[str, bool] = Field(default_factory=dict[str, bool])
    """Default flag states for running this pipeline (`ko.run(pipeline, frame, flags=spec.flags)`)."""
    steps: list[StepSpec | PipelineSpec | ParallelSpec]

    def build(self) -> Machine:
        return linear([step.build() for step in self.steps], name=self.name or _DEFAULT_NAME, flag=self.flag)

    @classmethod
    def from_node(cls, node: Machine, flags: dict[str, bool] | None = None) -> PipelineSpec:
        """Spec of a linear pipeline made of `ko.apply` steps, registered steps, sub-pipelines and parallel blocks."""
        _require_linear(node)
        return cls(
            name=node.name, flag=node.flag, flags=flags or {}, steps=[_spec_of(child) for child in node.nodes.values()]
        )

    def to_json(self) -> str:
        return self.model_dump_json(indent=2, exclude_defaults=True)

    @classmethod
    def from_json(cls, text: str) -> PipelineSpec:
        return cls.model_validate_json(text)

    def to_yaml(self) -> str:
        """YAML text (`pip install kiroshi-optics[yaml]`)."""
        return _yaml().safe_dump(self.model_dump(mode="json", exclude_defaults=True), sort_keys=False)

    @classmethod
    def from_yaml(cls, text: str) -> PipelineSpec:
        return cls.model_validate(_yaml().safe_load(text))

    def save(self, path: str | Path) -> Path:
        """Writes YAML or JSON depending on the suffix."""
        target = Path(path)
        target.write_text(self.to_json() if target.suffix == ".json" else self.to_yaml())
        return target

    @classmethod
    def load(cls, path: str | Path) -> PipelineSpec:
        source = Path(path)
        text = source.read_text()
        return cls.from_json(text) if source.suffix == ".json" else cls.from_yaml(text)


class ParallelSpec(BaseModel):
    """Branches that read the same frame and are merged (`ko.Parallel`)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    parallel: str
    """The block's name."""
    merge: MergeName = "strict"
    flag: str | None = None
    branches: dict[str, StepSpec | PipelineSpec | ParallelSpec]

    def build(self) -> Parallel:
        branches = {name: _named(branch, name).build() for name, branch in self.branches.items()}
        return Parallel(branches, name=self.parallel, merge=_MERGES[self.merge], flag=self.flag)

    @classmethod
    def from_node(cls, node: Parallel) -> ParallelSpec:
        names: list[MergeName] = [name for name, function in _MERGES.items() if function is node.merge]
        if not names:
            raise ValueError(f"parallel block {node.name!r} uses a custom merge, which cannot be described as a spec")
        branches = {name: _unnamed(_spec_of(child), name) for name, child in node.branches.items()}
        return cls(parallel=node.name, branches=branches, merge=names[0], flag=node.flag)


def _named[S: StepSpec | PipelineSpec | ParallelSpec](spec: S, name: str) -> S:
    """A sub-pipeline without a name takes the branch's name."""
    return spec.model_copy(update={"name": name}) if isinstance(spec, PipelineSpec) and spec.name is None else spec


def _unnamed[S: StepSpec | PipelineSpec | ParallelSpec](spec: S, name: str) -> S:
    """The branch's name is implied, so a sub-pipeline with the same name does not repeat it."""
    return spec.model_copy(update={"name": None}) if isinstance(spec, PipelineSpec) and spec.name == name else spec


def _yaml() -> Any:
    return import_module("yaml")


def _resolve(op: str) -> Callable[..., Any]:
    """`ops.x.f` -> `kiroshi.ops.x.f`; `package.module:function` -> that function."""
    module, name = _split_op(op)
    try:
        target: Any = getattr(import_module(module), name)
    except (ImportError, AttributeError) as error:
        raise ValueError(f"unknown op {op!r}: not registered and not importable ({error})") from None
    if not callable(target):
        raise ValueError(f"op {op!r} is not callable")
    return target


def _split_op(op: str) -> tuple[str, str]:
    module, _, name = op.rpartition(":") if ":" in op else op.rpartition(".")
    return (f"kiroshi.{module}" if module.split(".")[0] == "ops" else module), name


def _require_linear(machine: Machine) -> None:
    states = list(machine.nodes)
    chain = [(t.source, t.target) for t in machine.transitions if t.when is None]
    if chain != list(pairwise(states)) or len(chain) != len(machine.transitions):
        raise ValueError(f"only linear pipelines can be described as specs; {machine.name!r} branches")


def _spec_of(node: Node) -> StepSpec | PipelineSpec | ParallelSpec:
    if isinstance(node, Machine):
        return PipelineSpec.from_node(node)
    if isinstance(node, Parallel):
        return ParallelSpec.from_node(node)
    if isinstance(node, Apply):
        return _apply_spec(node)
    if isinstance(node, FunctionStep):
        return _step_spec(node)
    raise ValueError(f"{node.name!r} ({type(node).__name__}) cannot be described as a spec")


def _op_name(fn: Callable[..., Any]) -> str:
    module = fn.__module__
    if module.startswith(_OPS_PREFIX):
        return f"ops.{module.removeprefix(_OPS_PREFIX)}.{fn.__name__}"
    return f"{module}:{fn.__qualname__}"


def _apply_spec(step: Apply) -> StepSpec:
    sources = None if step.sources == _DEFAULT_SOURCES else list(step.sources)
    into = None if step.target == step.sources[0] else step.target
    name = None if step.name == step.fn.__name__ else step.name
    return StepSpec(op=_op_name(step.fn), args=step.kwargs, inputs=sources, into=into, name=name, flag=step.flag)


def _step_spec(step: FunctionStep) -> StepSpec:
    registered = _registered_name(step)
    args = step.params.model_dump(mode="json") if step.params is not None else {}
    return StepSpec(op=registered, args=args, name=step.name if step.name != registered else None, flag=step.flag)


def _registered_name(step: FunctionStep) -> str:
    for key, value in _REGISTRY.items():
        if value.fn is step.fn:
            return key
    raise ValueError(f"step {step.name!r} is not registered: call ko.register(...) on it first")
