"""`@step`: turns a plain function into a pipeline node."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from importlib import import_module
from typing import Any, NamedTuple, overload

from pydantic import BaseModel, ConfigDict, ValidationError

from kiroshi.cache import function_identity
from kiroshi.core.frame import Frame
from kiroshi.core.params import Params
from kiroshi.errors import MissingParamsError

type StepFunction = Callable[[Frame], Frame]
type ParamStepFunction = Callable[[Frame, Any], Frame]


class FunctionStep(BaseModel):
    """A function wrapped as a node, with its (validated) parameters, name and flag."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    fn: Callable[..., Frame]
    name: str
    flag: str | None = None
    params_type: type[Params] | None = None
    params: Params | None = None
    reads: tuple[str, ...] | None = None
    """Fields the step needs (`mask`, `extras.channel`, ...); `None` if undeclared (not checked)."""
    writes: tuple[str, ...] | None = None
    """Fields the step may write; `None` if undeclared (anything may be written)."""

    def __call__(self, frame: Frame) -> Frame:
        if self.params_type is None:
            return self.fn(frame)
        if self.params is None:
            raise MissingParamsError(f"step {self.name!r} needs parameters: call .configure(...) first")
        return self.fn(frame, self.params)

    @property
    def fingerprint(self) -> str | None:
        """Function (code and captured values) and parameters; `None` if the function cannot be identified."""
        identity = function_identity(self.fn)
        if identity is None:
            return None
        params = self.params.model_dump_json() if self.params is not None else ""
        return f"step:{identity}:{params}"

    def configure(self, **changes: Any) -> FunctionStep:
        """Same step with some parameters changed (validated by the `Params` model)."""
        if self.params_type is None:
            raise TypeError(f"step {self.name!r} takes no parameters")
        current = self.params.model_dump() if self.params is not None else {}
        return self.model_copy(update={"params": self.params_type.model_validate({**current, **changes})})

    def named(self, name: str) -> FunctionStep:
        return self.model_copy(update={"name": name})

    def with_flag(self, flag: str | None) -> FunctionStep:
        return self.model_copy(update={"flag": flag})

    def __reduce__(self) -> tuple[Any, ...]:
        # `@ko.step` rebinds the function's module name to the step, so the function cannot be pickled by
        # reference; pickle a (module, qualname) reference instead and resolve it back to the function.
        fields = {name: getattr(self, name) for name in ("name", "flag", "params_type", "params", "reads", "writes")}
        return (_rebuild, (_reference(self.fn), fields))

    def __repr__(self) -> str:
        flag = f", flag={self.flag!r}" if self.flag else ""
        return f"step({self.name!r}{flag}, params={self.params!r})"


@overload
def step(fn: StepFunction, /) -> FunctionStep: ...


@overload
def step(
    *,
    params: type[Params] | None = None,
    flag: str | None = None,
    name: str | None = None,
    reads: Sequence[str] | None = None,
    writes: Sequence[str] | None = None,
) -> Callable[[Callable[..., Frame]], FunctionStep]: ...


def step(
    fn: StepFunction | None = None,
    /,
    *,
    params: type[Params] | None = None,
    flag: str | None = None,
    name: str | None = None,
    reads: Sequence[str] | None = None,
    writes: Sequence[str] | None = None,
) -> FunctionStep | Callable[[Callable[..., Frame]], FunctionStep]:
    """Declares a step: `@ko.step` for `f(frame)`, or `@ko.step(params=P, flag="x")` for `f(frame, p: P)`.

    The parameters start from `P()`; if `P` has required fields, call `.configure(...)` before running it.
    `reads` and `writes` declare the fields the step uses, so `ko.check` can verify the pipeline's wiring.
    """

    def wrap(function: Callable[..., Frame]) -> FunctionStep:
        return FunctionStep(
            fn=function,
            name=name or function.__name__,
            flag=flag,
            params_type=params,
            params=_defaults(params),
            reads=None if reads is None else tuple(reads),
            writes=None if writes is None else tuple(writes),
        )

    return wrap(fn) if fn is not None else wrap


def _defaults(params: type[Params] | None) -> Params | None:
    if params is None:
        return None
    try:
        return params()
    except ValidationError:
        return None


class _Reference(NamedTuple):
    module: str
    qualname: str


def _reference(fn: Callable[..., Frame]) -> Callable[..., Frame] | _Reference:
    """(module, qualname) if that name resolves to this function or to a step wrapping it; else the function."""
    try:
        target = _resolve(fn.__module__, fn.__qualname__)
    except (AttributeError, ImportError):
        return fn
    return _Reference(fn.__module__, fn.__qualname__) if _unwrap(target) is fn else fn


def _resolve(module: str, qualname: str) -> object:
    target: object = import_module(module)
    for part in qualname.split("."):
        target = getattr(target, part)
    return target


def _unwrap(target: object) -> object:
    return target.fn if isinstance(target, FunctionStep) else target


def _rebuild(fn: Callable[..., Frame] | _Reference, fields: dict[str, Any]) -> FunctionStep:
    function: Any = _unwrap(_resolve(fn.module, fn.qualname)) if isinstance(fn, _Reference) else fn
    return FunctionStep(fn=function, **fields)
