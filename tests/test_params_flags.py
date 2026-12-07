from typing import Annotated

import pytest
from pydantic import Field, ValidationError

import kiroshi as ko


class Smooth(ko.Params):
    sigma: Annotated[float, Field(gt=0)] = 8.0
    mode: str = "reflect"


def test_params_validate_and_reject_unknown_fields() -> None:
    assert Smooth().sigma == 8.0
    with pytest.raises(ValidationError):
        Smooth(sigma=-1)
    with pytest.raises(ValidationError):
        Smooth.model_validate({"sigmaa": 2})


def test_params_replace_is_validated_and_keeps_the_rest() -> None:
    params = Smooth(mode="wrap").replace(sigma=2)
    assert params == Smooth(sigma=2, mode="wrap")
    with pytest.raises(ValidationError):
        params.replace(sigma=0)


def test_unlisted_flags_are_on() -> None:
    flags = ko.Flags(enabled={"hair": False})
    assert not flags.is_on("hair") and flags.is_on("anything")
    assert flags.toggle("hair").is_on("hair") and not flags.toggle("other").is_on("other")


def test_merged_flags_later_sources_win() -> None:
    base = ko.Flags(enabled={"a": False, "b": True})
    merged = base.merged({"b": False}, None, ko.Flags(enabled={"a": True}))
    assert merged.enabled == {"a": True, "b": False}


def test_flags_from_env() -> None:
    environ = {"KIROSHI_FLAG_SMOOTH_CHANNEL": "0", "KIROSHI_FLAG_HAIR": "yes", "OTHER": "0"}
    flags = ko.Flags.from_env(environ)
    assert flags.enabled == {"smooth_channel": False, "hair": True}
