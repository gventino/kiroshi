"""`Flags`: which flagged nodes are switched on."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Self

from pydantic import BaseModel, ConfigDict, Field

ENV_PREFIX = "KIROSHI_FLAG_"
_FALSE_WORDS = frozenset({"0", "false", "off", "no"})


class Flags(BaseModel):
    """Flag states. A flag that is not listed is on: nodes run unless something switches them off."""

    model_config = ConfigDict(frozen=True)

    enabled: dict[str, bool] = Field(default_factory=dict[str, bool])

    def is_on(self, flag: str) -> bool:
        return self.enabled.get(flag, True)

    def toggle(self, flag: str) -> Self:
        return self.set(**{flag: not self.is_on(flag)})

    def set(self, **states: bool) -> Self:
        return self.model_copy(update={"enabled": {**self.enabled, **states}})

    def merged(self, *others: Flags | Mapping[str, bool] | None) -> Flags:
        """These flags overridden by `others`, in order (later sources win)."""
        result = self
        for other in others:
            states = other.enabled if isinstance(other, Flags) else dict(other or {})
            result = result.set(**states)
        return result

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None, prefix: str = ENV_PREFIX) -> Flags:
        """Flags from variables such as `KIROSHI_FLAG_SMOOTH_CHANNEL=0` (names are lower-cased)."""
        source = os.environ if environ is None else environ
        states = {
            key.removeprefix(prefix).lower(): value.strip().lower() not in _FALSE_WORDS
            for key, value in source.items()
            if key.startswith(prefix)
        }
        return cls(enabled=states)
