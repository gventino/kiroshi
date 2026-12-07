"""Variants: a pipeline with some flags switched and some parameters changed."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import product as cartesian
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from kiroshi.core.configure import configure_all
from kiroshi.core.flags import Flags
from kiroshi.core.inspect import flags_of
from kiroshi.core.node import Node

type Space = Mapping[str, Mapping[str, Sequence[Any]]]
"""`{step path: {parameter: values}}`, e.g. `{"refine.closing": {"size": [3, 9, 25]}}`."""


class Variant(BaseModel):
    """A labelled change to a pipeline: flag states and `{step path: {parameter: value}}` overrides."""

    model_config = ConfigDict(frozen=True)

    label: str
    flags: Flags = Field(default_factory=Flags)
    overrides: dict[str, dict[str, Any]] = Field(default_factory=dict[str, dict[str, Any]])

    def apply_to(self, node: Node) -> Node:
        """The pipeline with this variant's parameters (flags are applied when it runs)."""
        return configure_all(node, self.overrides)

    def columns(self) -> dict[str, Any]:
        """Flat description for result tables: `flag:<name>` and `<path>.<parameter>` columns."""
        flags = {f"flag:{name}": state for name, state in self.flags.enabled.items()}
        params = {
            f"{path}.{name}": value for path, changes in self.overrides.items() for name, value in changes.items()
        }
        return flags | params

    def __add__(self, other: Variant) -> Variant:
        """Both variants at once (the other one wins on conflicts)."""
        overrides = {path: {**self.overrides.get(path, {}), **changes} for path, changes in other.overrides.items()}
        return Variant(
            label=f"{self.label} + {other.label}",
            flags=self.flags.merged(other.flags),
            overrides={**self.overrides, **overrides},
        )


def baseline(label: str = "baseline") -> Variant:
    """The pipeline as it is."""
    return Variant(label=label)


def ablation(node: Node, flags: Sequence[str] | None = None) -> list[Variant]:
    """Every on/off combination of `flags` (default: every flag in `node`), starting with all of them on.

    All on is labelled `full`; all off is `none`, or `none of a, b` when `flags` is a subset of the
    pipeline's flags (the others keep their defaults, so it is not the bare pipeline).
    """
    names = list(flags) if flags is not None else sorted(flags_of(node))
    subset = set(names) != set(flags_of(node))
    variants: list[Variant] = []
    for states in cartesian((True, False), repeat=len(names)):
        enabled = Flags(enabled=dict(zip(names, states, strict=True)))
        variants.append(Variant(label=_ablation_label(names, states, subset), flags=enabled))
    return variants


def _ablation_label(names: Sequence[str], states: Sequence[bool], subset: bool) -> str:
    on, off = _split(names, states)
    label = _partial_label(on, off) if off else "full"
    return _qualified(label, names) if subset else label


def _qualified(label: str, names: Sequence[str]) -> str:
    return f"none of {', '.join(names)}" if label == "none" else label


def _split(names: Sequence[str], states: Sequence[bool]) -> tuple[list[str], list[str]]:
    """(flags switched on, flags switched off)."""
    pairs = list(zip(names, states, strict=True))
    return [name for name, state in pairs if state], [name for name, state in pairs if not state]


def _partial_label(on: Sequence[str], off: Sequence[str]) -> str:
    if not on:
        return "none"
    return f"without {', '.join(off)}" if len(off) <= len(on) else f"only {', '.join(on)}"


def _axes(space: Space) -> list[tuple[str, str, Sequence[Any]]]:
    return [(path, name, values) for path, parameters in space.items() for name, values in parameters.items()]


def grid(space: Space) -> list[Variant]:
    """Every combination of the parameter values in `space`."""
    axes = _axes(space)
    return [_grid_variant(axes, values) for values in cartesian(*(values for _, _, values in axes))]


def _grid_variant(axes: Sequence[tuple[str, str, Sequence[Any]]], values: Sequence[Any]) -> Variant:
    overrides: dict[str, dict[str, Any]] = {}
    for (path, name, _), value in zip(axes, values, strict=True):
        overrides.setdefault(path, {})[name] = value
    label = "; ".join(f"{path}.{name}={value}" for (path, name, _), value in zip(axes, values, strict=True))
    return Variant(label=label, overrides=overrides)


def sensitivity(space: Space) -> list[Variant]:
    """One parameter at a time, the others at their current values."""
    return [
        Variant(label=f"{path}.{name}={value}", overrides={path: {name: value}})
        for path, name, values in _axes(space)
        for value in values
    ]


def product(first: Sequence[Variant], second: Sequence[Variant]) -> list[Variant]:
    """Every variant of `first` combined with every variant of `second`."""
    return [a + b for a in first for b in second]
