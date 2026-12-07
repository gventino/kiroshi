"""`Params`: the base class for step parameters."""

from typing import Any, Self

from pydantic import BaseModel, ConfigDict


class Params(BaseModel):
    """Frozen, validated parameters. Unknown fields are rejected, so typos fail loudly."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    def replace(self, **changes: Any) -> Self:
        """Validated copy with some fields changed."""
        return self.model_validate({**self.model_dump(), **changes})
