import pickle
from typing import Annotated

import numpy as np
import pytest
from pydantic import Field, ValidationError

import kiroshi as ko
from kiroshi.errors import MissingParamsError
from steps import increment


class Scale(ko.Params):
    factor: Annotated[float, Field(gt=0)] = 2.0


class Required(ko.Params):
    value: int


@ko.step(params=Scale, flag="scale")
def scale(frame: ko.Frame, p: Scale) -> ko.Frame:
    return frame.replace(image=frame.image * p.factor)


def test_bare_decorator(frame: ko.Frame) -> None:
    assert increment.name == "increment" and increment.flag is None and increment.params is None
    assert increment(frame).meta == {"n": 1}


def test_decorator_with_params_and_flag(frame: ko.Frame) -> None:
    ones = frame.replace(image=np.ones((2, 2)))
    assert scale.name == "scale" and scale.flag == "scale" and scale.params == Scale()
    assert scale(ones).image[0, 0] == 2.0
    assert scale.configure(factor=3)(ones).image[0, 0] == 3.0


def test_configure_validates_and_keeps_the_original() -> None:
    assert scale.configure(factor=5).params == Scale(factor=5)
    assert scale.params == Scale()
    with pytest.raises(ValidationError):
        scale.configure(factor=0)


def test_configure_on_step_without_params_fails() -> None:
    with pytest.raises(TypeError, match="takes no parameters"):
        increment.configure(x=1)


def test_required_params_must_be_configured(frame: ko.Frame) -> None:
    @ko.step(params=Required)
    def needs(frame: ko.Frame, p: Required) -> ko.Frame:
        return frame.with_meta(value=p.value)

    with pytest.raises(MissingParamsError, match="configure"):
        needs(frame)
    assert needs.configure(value=7)(frame).meta == {"value": 7}


def test_named_and_with_flag() -> None:
    renamed = increment.named("count").with_flag("counting")
    assert (renamed.name, renamed.flag) == ("count", "counting")
    assert (increment.name, increment.flag) == ("increment", None)


def test_steps_are_nodes() -> None:
    assert isinstance(increment, ko.Node) and isinstance(scale, ko.Node)


def test_decorated_steps_pickle_by_reference() -> None:
    restored = pickle.loads(pickle.dumps(scale.configure(factor=4)))
    assert restored.fn is scale.fn and restored.params == Scale(factor=4) and restored.flag == "scale"
