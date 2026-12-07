"""`@step`: turns a plain function into a pipeline node."""

from collections.abc import Callable
from typing import Any, overload

from pydantic import BaseModel, ConfigDict, ValidationError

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

    def __call__(self, frame: Frame) -> Frame:
        if self.params_type is None:
            return self.fn(frame)
        if self.params is None:
            raise MissingParamsError(f"step {self.name!r} needs parameters: call .configure(...) first")
        return self.fn(frame, self.params)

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

    def __repr__(self) -> str:
        flag = f", flag={self.flag!r}" if self.flag else ""
        return f"step({self.name!r}{flag}, params={self.params!r})"


@overload
def step(fn: StepFunction, /) -> FunctionStep: ...


@overload
def step(
    *, params: type[Params] | None = None, flag: str | None = None, name: str | None = None
) -> Callable[[Callable[..., Frame]], FunctionStep]: ...


def step(
    fn: StepFunction | None = None,
    /,
    *,
    params: type[Params] | None = None,
    flag: str | None = None,
    name: str | None = None,
) -> FunctionStep | Callable[[Callable[..., Frame]], FunctionStep]:
    """Declares a step: `@ko.step` for `f(frame)`, or `@ko.step(params=P, flag="x")` for `f(frame, p: P)`.

    The parameters start from `P()`; if `P` has required fields, call `.configure(...)` before running it.
    """

    def wrap(function: Callable[..., Frame]) -> FunctionStep:
        return FunctionStep(
            fn=function,
            name=name or function.__name__,
            flag=flag,
            params_type=params,
            params=_defaults(params),
        )

    return wrap(fn) if fn is not None else wrap


def _defaults(params: type[Params] | None) -> Params | None:
    if params is None:
        return None
    try:
        return params()
    except ValidationError:
        return None
