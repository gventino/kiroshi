"""`ko.apply`: any array function as a pipeline step, reading and writing frame fields."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict

from kiroshi.cache import function_identity, value_key
from kiroshi.core.frame import Frame

_FIELDS = frozenset({"image", "mask", "contour", "reference"})
OPTIONAL = "?"
_MAPPINGS = frozenset({"extras", "meta"})


def read_field(frame: Frame, ref: str) -> Any:
    """Value of `image`, `mask`, `contour`, `reference`, `extras.<name>` or `meta.<name>`.

    A trailing `?` makes the field optional: a missing extra or meta value reads as `None` instead of failing.
    """
    if ref.endswith(OPTIONAL):
        return _read_optional(frame, ref.removesuffix(OPTIONAL))
    mapping, _, key = _parse(ref)
    if mapping in _FIELDS:
        return getattr(frame, mapping)
    return frame.extra(key) if mapping == "extras" else frame.meta[key]


def _read_optional(frame: Frame, ref: str) -> Any:
    mapping, _, key = _parse(ref)
    if mapping in _FIELDS:
        return getattr(frame, mapping)
    return (frame.extras if mapping == "extras" else frame.meta).get(key)


def write_field(frame: Frame, ref: str, value: Any) -> Frame:
    """Frame with `ref` set to `value` (a new mask drops the old contour, as in `Frame.replace`)."""
    mapping, _, key = _parse(ref)
    if mapping in _FIELDS:
        return frame.replace(**{mapping: value})
    return frame.with_extra(key, value) if mapping == "extras" else frame.with_meta(**{key: value})


def _parse(ref: str) -> tuple[str, str, str]:
    mapping, dot, key = ref.partition(".")
    valid = (mapping in _FIELDS and not dot) or (mapping in _MAPPINGS and bool(key))
    if not valid:
        raise ValueError(f"invalid field {ref!r}: use image, mask, contour, reference, extras.<name> or meta.<name>")
    return mapping, dot, key


class Apply(BaseModel):
    """Calls `fn(*inputs, **kwargs)` with values read from `sources` and stores the result in `target`."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    fn: Callable[..., Any]
    kwargs: dict[str, Any]
    sources: tuple[str, ...] = ("image",)
    target: str = "image"
    name: str
    flag: str | None = None

    def __call__(self, frame: Frame) -> Frame:
        inputs = [read_field(frame, ref) for ref in self.sources]
        return write_field(frame, self.target, self.fn(*inputs, **self.kwargs))

    @property
    def reads(self) -> tuple[str, ...]:
        """Required inputs (optional `?` inputs are not required)."""
        return tuple(ref for ref in self.sources if not ref.endswith(OPTIONAL))

    @property
    def writes(self) -> tuple[str, ...]:
        return (self.target,)

    @property
    def fingerprint(self) -> str | None:
        """Function (code and captured values), arguments and fields; `None` if something cannot be identified."""
        identity = function_identity(self.fn)
        arguments = [value_key(value) for value in self.kwargs.values()]
        if identity is None or None in arguments:
            return None
        names = ",".join(f"{key}={value}" for key, value in zip(self.kwargs, arguments, strict=True))
        return f"apply:{identity}:{names}:{','.join(self.sources)}->{self.target}"

    def on(self, *sources: str, into: str | None = None) -> Apply:
        """Reads `sources` (positional inputs, in order) and writes into `into` (default: the first source).

        End a source with `?` (`"extras.valid?"`) to pass `None` when it is missing.
        """
        target = into or sources[0].removesuffix(OPTIONAL)
        for ref in sources:
            _parse(ref.removesuffix(OPTIONAL))
        _parse(target)
        _check_signature(self.fn, len(sources), self.kwargs)
        return self.model_copy(update={"sources": sources, "target": target})

    def configure(self, **changes: Any) -> Apply:
        """Same step with some keyword arguments changed (checked against the function's signature)."""
        kwargs = {**self.kwargs, **changes}
        _check_signature(self.fn, len(self.sources), kwargs)
        return self.model_copy(update={"kwargs": kwargs})

    def named(self, name: str) -> Apply:
        return self.model_copy(update={"name": name})

    def with_flag(self, flag: str | None) -> Apply:
        return self.model_copy(update={"flag": flag})

    def __repr__(self) -> str:
        arguments = ", ".join(f"{key}={value!r}" for key, value in self.kwargs.items())
        return f"apply({self.name}({arguments}): {', '.join(self.sources)} -> {self.target})"


def apply(fn: Callable[..., Any], /, **kwargs: Any) -> Apply:
    """Step that runs `fn(frame.image, **kwargs)` and stores the result in `frame.image`.

    Use `.on(...)` to read other fields or several inputs and to write elsewhere, for example
    `ko.apply(ops.threshold.otsu).on("extras.channel", into="mask")`. Keyword names are checked
    against `fn`'s signature right away, so typos fail when the pipeline is built.
    """
    _check_signature(fn, 1, kwargs, partial=True)
    return Apply(fn=fn, kwargs=kwargs, name=fn.__name__)


def _check_signature(fn: Callable[..., Any], inputs: int, kwargs: Mapping[str, Any], partial: bool = False) -> None:
    """Fails if `fn` cannot take `inputs` positional values plus `kwargs` (`partial`: more inputs may come)."""
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):  # builtins without a signature: nothing to check
        return
    placeholders: Sequence[None] = [None] * inputs
    try:
        (signature.bind_partial if partial else signature.bind)(*placeholders, **kwargs)
    except TypeError as error:
        raise TypeError(f"{fn.__name__}: {error}") from None
