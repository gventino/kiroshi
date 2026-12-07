"""How the outputs of parallel branches are combined into one frame.

A branch's changes are described as a flat dict: changed fixed fields by name (`"mask"`) and new or
replaced `extras`/`meta` keys with a prefix (`"extras.channel"`, `"meta.threshold"`).
"""

from collections.abc import Callable, Mapping
from typing import Any

from kiroshi.core.frame import Frame
from kiroshi.errors import MergeConflictError

type Merge = Callable[[Frame, Mapping[str, Frame]], Frame]
"""Combines the frame given to every branch with each branch's output (keyed by branch name)."""

_FIELDS = ("image", "mask", "contour", "reference")
_MAPPINGS = ("extras", "meta")


def changes(base: Frame, result: Frame) -> dict[str, Any]:
    """What a branch wrote, compared with the frame it received (by identity)."""
    written = {name: getattr(result, name) for name in _FIELDS if getattr(result, name) is not getattr(base, name)}
    for mapping in _MAPPINGS:
        written |= _mapping_changes(mapping, getattr(base, mapping), getattr(result, mapping))
    return written


def _mapping_changes(mapping: str, before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    return {f"{mapping}.{key}": value for key, value in after.items() if before.get(key) is not value}


def apply(base: Frame, written: Mapping[str, Any]) -> Frame:
    """`base` with the written changes. A new mask without a new contour drops the old contour."""
    fields = {name: value for name, value in written.items() if name in _FIELDS}
    if "mask" in fields:
        fields.setdefault("contour", None)
    for mapping in _MAPPINGS:
        fields[mapping] = {**getattr(base, mapping), **_unprefixed(mapping, written)}
    return base.model_copy(update=fields)


def _unprefixed(mapping: str, written: Mapping[str, Any]) -> dict[str, Any]:
    prefix = f"{mapping}."
    return {name.removeprefix(prefix): value for name, value in written.items() if name.startswith(prefix)}


def strict(base: Frame, results: Mapping[str, Frame], /) -> Frame:
    """Default policy: every branch's changes are kept; two branches writing the same field or key fail."""
    owners: dict[str, str] = {}
    written: dict[str, Any] = {}
    for branch, result in results.items():
        for key, value in changes(base, result).items():
            _claim(owners, key, branch)
            written[key] = value
    return apply(base, written)


def _claim(owners: dict[str, str], key: str, branch: str) -> None:
    if key in owners:
        raise MergeConflictError(f"branches {owners[key]!r} and {branch!r} both wrote {key!r}")
    owners[key] = branch


def last_wins(base: Frame, results: Mapping[str, Frame], /) -> Frame:
    """Every branch's changes are kept; on conflict, the branch listed last wins."""
    written: dict[str, Any] = {}
    for result in results.values():
        written |= changes(base, result)
    return apply(base, written)


def namespaced(base: Frame, results: Mapping[str, Frame], /) -> Frame:
    """`extras`/`meta` keys are prefixed with the branch name (`meta.border.energy`); fixed fields use `strict`."""
    renamed = {
        branch: apply(base, {_prefixed(branch, key): value for key, value in changes(base, result).items()})
        for branch, result in results.items()
    }
    return strict(base, renamed)


def _prefixed(branch: str, key: str) -> str:
    mapping, dot, name = key.partition(".")
    return f"{mapping}.{branch}.{name}" if dot else key
