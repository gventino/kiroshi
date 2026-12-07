"""`Frame`: the immutable context that travels through a pipeline."""

from typing import Any, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from kiroshi.types import Contour, Image, Mask

_IMAGE_DIMS = (2, 3)
_POINT_DIMS = 2


class Frame(BaseModel):
    """Image, segmentation, contour and reference, plus free `extras` (arrays) and `meta` (small values).

    Frames are never modified: steps return new ones with `replace`, `with_extra` or `with_meta`.
    Replacing `mask` drops the old `contour` unless a new one is given, so a stale contour never survives.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    image: Image
    mask: Mask | None = None
    contour: Contour | None = None
    reference: Mask | None = None
    extras: dict[str, NDArray[Any]] = Field(default_factory=dict[str, NDArray[Any]])
    meta: dict[str, Any] = Field(default_factory=dict[str, Any])

    @model_validator(mode="after")
    def _check_arrays(self) -> Self:
        if self.image.ndim not in _IMAGE_DIMS:
            raise ValueError(f"image must be 2-D or 3-D, got {self.image.ndim}-D")
        _check_mask("mask", self.mask, self.image)
        _check_mask("reference", self.reference, self.image)
        _check_contour(self.contour)
        return self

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

    def validated(self) -> Frame:
        """Runs the validators again (used by `ko.run(..., validate=True)` on every step output)."""
        return type(self).model_validate(dict(self))

    # Arrays make field-wise equality and hashing meaningless: frames compare by identity.
    def __eq__(self, other: object) -> bool:
        return self is other

    def __hash__(self) -> int:
        return id(self)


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
