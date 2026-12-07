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
(`package.module:function`), or the name of a step or function registered with `ko.register`.

Machines with guarded transitions are described with a `machine:` block; guards and custom merges are
referred to by the names they were registered with (`ko.register_guard`, `ko.register_merge`):

```yaml
machine: adaptive
initial: measure
finals: [dark, light]
states:
  measure: {op: ops.color.to_gray, into: extras.gray}
  dark: {op: ops.threshold.otsu, inputs: [extras.gray], into: mask}
  light: {op: ops.threshold.adaptive, inputs: [extras.gray], into: mask}
transitions:
  - {from: measure, to: dark, when: is_dark}
  - {from: measure, to: light}
```
"""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from itertools import pairwise
from pathlib import Path
from typing import Any, Self, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from kiroshi.core import merge
from kiroshi.core.apply import Apply, apply
from kiroshi.core.machine import Guard, Machine, Transition, linear
from kiroshi.core.node import Node
from kiroshi.core.parallel import Parallel
from kiroshi.core.step import FunctionStep

_REGISTRY: dict[str, FunctionStep] = {}
Registrable = TypeVar("Registrable", bound=Callable[..., Any])
"""A step or a function (a module-level variable, so the API docs can resolve it)."""
_FUNCTIONS: dict[str, Callable[..., Any]] = {}
_GUARDS: dict[str, Guard] = {}
_OPS_PREFIX = "kiroshi.ops."
_DEFAULT_SOURCES = ("image",)
_DEFAULT_NAME = "pipeline"

_MERGES: dict[str, merge.Merge] = {
    "strict": merge.strict,
    "last_wins": merge.last_wins,
    "namespaced": merge.namespaced,
}


def register(item: Registrable, name: str | None = None) -> Registrable:  # noqa: UP047 - see Registrable
    """Makes a `@ko.step` step or a plain function usable as `op` in specs (also works as a decorator).

    A plain function is wrapped like `ko.apply(function, **args)` with the spec's `inputs` and `into`.
    """
    _store(item, name)
    return item


def _store(item: Callable[..., Any], name: str | None) -> None:
    if isinstance(item, FunctionStep):
        _REGISTRY[name or item.name] = item
    else:
        _FUNCTIONS[name or item.__name__] = item


def register_guard(guard: Guard, name: str | None = None) -> Guard:
    """Makes a transition guard usable by name (`when:`) in machine specs (also works as a decorator)."""
    _GUARDS[name or guard.__name__] = guard
    return guard


def register_merge(function: merge.Merge, name: str | None = None) -> merge.Merge:
    """Makes a merge function usable by name (`merge:`) in parallel blocks (also works as a decorator)."""
    _MERGES[name or function.__name__] = function
    return function


def _lookup[V](registry: dict[str, V], name: str, kind: str) -> V:
    if name not in registry:
        raise ValueError(f"unknown {kind} {name!r}: register it first (known: {', '.join(sorted(registry))})")
    return registry[name]


def _name_in(registry: dict[str, Any], value: object) -> str | None:
    return next((key for key, item in registry.items() if item is value), None)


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
        step = apply(_function(self.op), **self.args)
        step = step.on(*self.inputs, into=self.into) if self.inputs else step.on("image", into=self.into)
        return step.named(self.name or step.name).with_flag(self.flag)

    def _registered(self, step: FunctionStep) -> Node:
        configured = step.configure(**self.args) if self.args else step
        return configured.named(self.name or step.name).with_flag(self.flag or step.flag)


class _Document(BaseModel):
    """Text and file formats shared by the top-level specs."""

    model_config = ConfigDict(frozen=True, extra="forbid", validate_by_name=True, validate_by_alias=True)

    def to_json(self) -> str:
        return self.model_dump_json(indent=2, exclude_defaults=True, by_alias=True)

    @classmethod
    def from_json(cls, text: str) -> Self:
        return cls.model_validate_json(text)

    def to_yaml(self) -> str:
        """YAML text (`pip install kiroshi-optics[yaml]`)."""
        data = self.model_dump(mode="json", exclude_defaults=True, by_alias=True)
        return _yaml().safe_dump(data, sort_keys=False)

    @classmethod
    def from_yaml(cls, text: str) -> Self:
        return cls.model_validate(_yaml().safe_load(text))

    def save(self, path: str | Path) -> Path:
        """Writes YAML or JSON depending on the suffix."""
        target = Path(path)
        target.write_text(self.to_json() if target.suffix == ".json" else self.to_yaml())
        return target

    @classmethod
    def load(cls, path: str | Path) -> Self:
        source = Path(path)
        text = source.read_text()
        return cls.from_json(text) if source.suffix == ".json" else cls.from_yaml(text)


class PipelineSpec(_Document):
    name: str | None = None
    """Defaults to the branch name inside a `parallel` block, and to `pipeline` elsewhere."""
    flag: str | None = None
    flags: dict[str, bool] = Field(default_factory=dict[str, bool])
    """Default flag states for running this pipeline (`ko.run(pipeline, frame, flags=spec.flags)`)."""
    steps: list[StepSpec | PipelineSpec | ParallelSpec | MachineSpec]

    def build(self) -> Machine:
        return linear([step.build() for step in self.steps], name=self.name or _DEFAULT_NAME, flag=self.flag)

    @classmethod
    def from_node(cls, node: Machine, flags: dict[str, bool] | None = None) -> PipelineSpec:
        """Spec of a linear pipeline made of `ko.apply` steps, registered steps, sub-pipelines and parallel blocks."""
        _require_linear(node)
        return cls(
            name=node.name, flag=node.flag, flags=flags or {}, steps=[_spec_of(child) for child in node.nodes.values()]
        )


class ParallelSpec(BaseModel):
    """Branches that read the same frame and are merged (`ko.Parallel`)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    parallel: str
    """The block's name."""
    merge: str = "strict"
    """`strict`, `last_wins`, `namespaced` or the name of a merge registered with `ko.register_merge`."""
    flag: str | None = None
    branches: dict[str, StepSpec | PipelineSpec | ParallelSpec | MachineSpec]

    def build(self) -> Parallel:
        branches = {name: _named(branch, name).build() for name, branch in self.branches.items()}
        return Parallel(branches, name=self.parallel, merge=_lookup(_MERGES, self.merge, "merge"), flag=self.flag)

    @classmethod
    def from_node(cls, node: Parallel) -> ParallelSpec:
        name = _name_in(_MERGES, node.merge)
        if name is None:
            raise ValueError(f"parallel block {node.name!r} uses an unregistered merge: call ko.register_merge on it")
        branches = {key: _unnamed(_spec_of(child), key) for key, child in node.branches.items()}
        return cls(parallel=node.name, branches=branches, merge=name, flag=node.flag)


class TransitionSpec(BaseModel):
    """`{from: a, to: b, when: guard_name}`; without `when`, the transition is always taken."""

    model_config = ConfigDict(frozen=True, extra="forbid", validate_by_name=True, validate_by_alias=True)

    source: str = Field(alias="from")
    target: str = Field(alias="to")
    when: str | None = None

    def build(self) -> Transition:
        guard = None if self.when is None else _lookup(_GUARDS, self.when, "guard")
        return Transition(self.source, self.target, guard)

    @classmethod
    def from_transition(cls, transition: Transition) -> TransitionSpec:
        name = None if transition.when is None else _name_in(_GUARDS, transition.when)
        if transition.when is not None and name is None:
            raise ValueError(f"guard {transition.label!r} is not registered: call ko.register_guard on it")
        return cls.model_validate({"from": transition.source, "to": transition.target, "when": name})


class MachineSpec(_Document):
    """A state machine: states are steps or blocks, transitions are guarded by registered guards."""

    machine: str
    """The machine's name."""
    initial: str
    finals: list[str]
    flag: str | None = None
    states: dict[str, StepSpec | PipelineSpec | ParallelSpec | MachineSpec]
    transitions: list[TransitionSpec]

    def build(self) -> Machine:
        nodes = {name: _named(state, name).build() for name, state in self.states.items()}
        transitions = [transition.build() for transition in self.transitions]
        finals = set(self.finals)
        return Machine(
            name=self.machine, nodes=nodes, transitions=transitions, initial=self.initial, finals=finals, flag=self.flag
        )

    @classmethod
    def from_node(cls, node: Machine) -> MachineSpec:
        return cls(
            machine=node.name,
            initial=node.initial,
            finals=sorted(node.finals),
            flag=node.flag,
            states={name: _unnamed(_spec_of(state), name) for name, state in node.nodes.items()},
            transitions=[TransitionSpec.from_transition(transition) for transition in node.transitions],
        )


def spec_of(node: Machine) -> PipelineSpec | MachineSpec:
    """The spec of a pipeline (linear) or of a machine (with guarded transitions)."""
    return PipelineSpec.from_node(node) if _is_linear(node) else MachineSpec.from_node(node)


def _named[S: StepSpec | PipelineSpec | ParallelSpec | MachineSpec](spec: S, name: str) -> S:
    """A sub-pipeline without a name takes the branch's name."""
    return spec.model_copy(update={"name": name}) if isinstance(spec, PipelineSpec) and spec.name is None else spec


def _unnamed[S: StepSpec | PipelineSpec | ParallelSpec | MachineSpec](spec: S, name: str) -> S:
    """The branch's name is implied, so a sub-pipeline with the same name does not repeat it."""
    return spec.model_copy(update={"name": None}) if isinstance(spec, PipelineSpec) and spec.name == name else spec


def _yaml() -> Any:
    return import_module("yaml")


def _function(op: str) -> Callable[..., Any]:
    """A registered function, else an importable one."""
    return _FUNCTIONS[op] if op in _FUNCTIONS else _resolve(op)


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


def _is_linear(machine: Machine) -> bool:
    chain = [(t.source, t.target) for t in machine.transitions if t.when is None]
    return chain == list(pairwise(machine.nodes)) and len(chain) == len(machine.transitions)


def _require_linear(machine: Machine) -> None:
    if not _is_linear(machine):
        raise ValueError(f"{machine.name!r} branches: describe it with MachineSpec (or ko.spec_of)")


def _spec_of(node: Node) -> StepSpec | PipelineSpec | ParallelSpec | MachineSpec:
    if isinstance(node, Machine):
        return spec_of(node)
    if isinstance(node, Parallel):
        return ParallelSpec.from_node(node)
    if isinstance(node, Apply):
        return _apply_spec(node)
    if isinstance(node, FunctionStep):
        return _step_spec(node)
    raise ValueError(f"{node.name!r} ({type(node).__name__}) cannot be described as a spec")


def _op_name(fn: Callable[..., Any]) -> str:
    registered = _name_in(_FUNCTIONS, fn)
    if registered is not None:
        return registered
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
