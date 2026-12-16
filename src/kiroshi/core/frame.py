"""`Frame`: the immutable context that travels through a pipeline."""

from __future__ import annotations

from typing import Annotated, Any, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, SkipValidation, model_validator

from kiroshi import backend
from kiroshi.types import Contour, Image, Mask

_IMAGE_DIMS = (2, 3)
_POINT_DIMS = 2


class Frame(BaseModel):
    """Image, segmentation, contour and reference, plus free `extras` (arrays) and `meta` (small values).

    Frames are never modified: steps return new ones with `replace`, `with_extra` or `with_meta`.
    Replacing `mask` drops the old `contour` unless a new one is given, so a stale contour never survives.
    Arrays may live on any backend (`ko.backend`); `to` moves them all.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    image: Annotated[Image, SkipValidation]
    mask: Annotated[Mask | None, SkipValidation] = None
    contour: Annotated[Contour | None, SkipValidation] = None
    reference: Annotated[Mask | None, SkipValidation] = None
    extras: Annotated[dict[str, NDArray[Any]], SkipValidation] = Field(default_factory=dict[str, NDArray[Any]])
    meta: dict[str, Any] = Field(default_factory=dict[str, Any])

    @model_validator(mode="after")
    def _check_arrays(self) -> Self:
        _check_types(self)
        if self.image.ndim not in _IMAGE_DIMS:
            raise ValueError(f"image must be 2-D or 3-D, got {self.image.ndim}-D")
        _check_mask("mask", self.mask, self.image)
        _check_mask("reference", self.reference, self.image)
        _check_contour(self.contour)
        freeze(self)
        return self

    @property
    def backend(self) -> str:
        """Name of the backend the image lives on (`numpy` for host memory)."""
        return backend.name_of(self.image)

    def to(self, name: str) -> Frame:
        """The same frame with every array on the backend `name` (itself if they all are already there)."""
        fields = {key: getattr(self, key) for key in _ARRAY_FIELDS}
        moved = backend.move(fields, name)
        return self if _same_arrays(fields, moved) else freeze(self.model_copy(update=moved))

    @property
    def size(self) -> tuple[int, int]:
        """(width, height), the order OpenCV uses."""
        return self.image.shape[1], self.image.shape[0]

    def replace(self, **fields: Any) -> Frame:
        """New frame with some fields replaced, without revalidation (use `validated` to check it)."""
        if "mask" in fields and "contour" not in fields:
            fields["contour"] = None
        return self.model_copy(update=fields)

    def with_extra(self, name: str, array: NDArray[Any]) -> Frame:
        return self.model_copy(update={"extras": {**self.extras, name: array}})

    def with_meta(self, **values: Any) -> Frame:
        return self.model_copy(update={"meta": {**self.meta, **values}})

    def extra(self, name: str) -> NDArray[Any]:
        """An intermediate array; raises `KeyError` listing the available names."""
        if name not in self.extras:
            raise KeyError(f"no extra {name!r}; available: {sorted(self.extras)}")
        return self.extras[name]

    def arrays(self) -> list[NDArray[Any]]:
        """Every array the frame holds (fixed fields and extras)."""
        fixed = [self.image, self.mask, self.contour, self.reference]
        return [array for array in [*fixed, *self.extras.values()] if array is not None]

    def describe(self) -> str:
        """One line per field, for error messages: dtype and shape of arrays, names of `meta` keys."""
        names = ("image", "mask", "contour", "reference")
        lines = [f"{name}: {_shape(getattr(self, name))}" for name in names if getattr(self, name) is not None]
        lines += [f"extras.{name}: {_shape(array)}" for name, array in self.extras.items()]
        return "; ".join(lines + ([f"meta: {', '.join(self.meta)}"] if self.meta else []))

    def validated(self) -> Frame:
        """Runs the validators again (used by `ko.run(..., validate=True)` on every step output)."""
        return type(self).model_validate(dict(self))

    # Arrays make field-wise equality and hashing meaningless: frames compare by identity.
    def __eq__(self, other: object) -> bool:
        return self is other

    def __hash__(self) -> int:
        return id(self)


def freeze(frame: Frame) -> Frame:
    """Makes every array of the frame read-only, so a step that modifies its input fails instead of
    silently corrupting other branches, the cache or the trace. Costs nothing: no data is copied.
    Only NumPy arrays can be protected: arrays on a device have no read-only flag."""
    for array in frame.arrays():
        if backend.name_of(array) == backend.NUMPY and array.flags.writeable:
            array.flags.writeable = False
    return frame


_ARRAY_FIELDS = ("image", "mask", "contour", "reference", "extras")


def _shape(array: NDArray[Any]) -> str:
    where = backend.name_of(array)
    return f"{array.dtype} {tuple(array.shape)}" + ("" if where == backend.NUMPY else f" on {where}")


def _named_arrays(fields: dict[str, Any]) -> dict[str, Any]:
    """The array fields by name (`extras.<name>` for extras), `None` included."""
    extras: dict[str, Any] = fields["extras"]
    fixed = {name: value for name, value in fields.items() if name != "extras"}
    return {**fixed, **{f"extras.{key}": array for key, array in extras.items()}}


def _same_arrays(before: dict[str, Any], after: dict[str, Any]) -> bool:
    moved = _named_arrays(after)
    return all(moved[name] is array for name, array in _named_arrays(before).items())


def _array_or_none(value: object) -> bool:
    return value is None or backend.is_array(value)


def _check_types(frame: Frame) -> None:
    named = _named_arrays({key: getattr(frame, key) for key in _ARRAY_FIELDS})
    wrong = [name for name, value in named.items() if not _array_or_none(value)]
    if wrong:
        raise ValueError(f"{wrong[0]} must be an array, got {type(named[wrong[0]]).__name__}")


def _check_mask(name: str, mask: Mask | None, image: Image) -> None:
    if mask is None:
        return
    if mask.dtype != np.bool_:
        raise ValueError(f"{name} must be boolean, got {mask.dtype}")
    if mask.shape != image.shape[:2]:
        raise ValueError(f"{name} shape {mask.shape} does not match image {image.shape[:2]}")


def _check_contour(contour: Contour | None) -> None:
    if contour is not None and (contour.ndim != _POINT_DIMS or contour.shape[1] != _POINT_DIMS):
        raise ValueError(f"contour must be an (N, 2) array, got shape {contour.shape}")
