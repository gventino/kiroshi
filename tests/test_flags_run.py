import numpy as np
import pytest
from pydantic import ValidationError

import kiroshi as ko
from kiroshi.errors import MergeConflictError, StepError
from steps import increment, other_threshold, threshold_meta

counted = increment.with_flag("count")


def test_disabled_nodes_are_skipped(frame: ko.Frame) -> None:
    pipeline = ko.Pipeline.linear([counted, increment])
    assert ko.run(pipeline, frame).meta["n"] == 2
    assert ko.run(pipeline, frame, flags={"count": False}).meta["n"] == 1


def test_flag_on_a_whole_machine(frame: ko.Frame) -> None:
    inner = ko.Pipeline.linear([increment, increment], name="inner", flag="inner")
    pipeline = ko.Pipeline.linear([increment, inner])
    assert ko.run(pipeline, frame, flags=ko.Flags(enabled={"inner": False})).meta["n"] == 1


def test_context_applies_to_nested_runs_and_run_overrides_it(frame: ko.Frame) -> None:
    pipeline = ko.Pipeline.linear([counted, increment])
    with ko.context(flags=ko.Flags(enabled={"count": False})):
        assert pipeline(frame).meta["n"] == 1
        assert ko.run(pipeline, frame, flags={"count": True}).meta["n"] == 2
    assert pipeline(frame).meta["n"] == 2


@ko.step
def breaks_mask(frame: ko.Frame) -> ko.Frame:
    return frame.replace(mask=np.zeros((1, 1), bool))


def test_validate_frames_catches_broken_steps(frame: ko.Frame) -> None:
    assert ko.run(breaks_mask, frame).mask is not None
    with ko.context(validate_frames=True), pytest.raises(StepError, match="breaks_mask") as failure:
        ko.run(breaks_mask, frame)
    assert isinstance(failure.value.__cause__, ValidationError)


def test_flags_of_lists_nested_flags() -> None:
    inner = ko.Pipeline.linear([counted], name="inner", flag="inner")
    pipeline = ko.Pipeline.linear([counted, inner], name="outer")
    assert ko.flags_of(pipeline) == {
        "count": [("outer", "increment"), ("outer", "inner", "increment")],
        "inner": [("outer", "inner")],
    }


@ko.step
def divides_by_zero(frame: ko.Frame) -> ko.Frame:
    return frame.with_meta(x=1 / 0)


@ko.step
def scribbles_on_input(frame: ko.Frame) -> ko.Frame:
    frame.image[0, 0] = 255
    return frame


def test_step_errors_say_where_and_with_what_input(frame: ko.Frame) -> None:
    inner = ko.Pipeline.linear([increment, divides_by_zero], name="inner")
    with pytest.raises(StepError) as failure:
        ko.run(ko.Pipeline.linear([inner], name="outer"), frame.with_extra("gray", np.zeros((4, 6))))
    message = str(failure.value)
    assert "'outer / inner / divides_by_zero'" in message and "ZeroDivisionError" in message
    assert "image: uint8 (4, 6, 3)" in message and "extras.gray: float64 (4, 6)" in message and "meta: n" in message
    assert failure.value.path == ("outer", "inner", "divides_by_zero")
    assert isinstance(failure.value.__cause__, ZeroDivisionError)


def test_kiroshi_errors_are_not_wrapped(frame: ko.Frame) -> None:
    with pytest.raises(MergeConflictError):
        ko.run(ko.Parallel({"a": threshold_meta, "b": other_threshold}), frame)


def test_frames_are_read_only(frame: ko.Frame) -> None:
    assert not frame.image.flags.writeable
    with pytest.raises(StepError, match="read-only"):
        ko.run(scribbles_on_input, frame)
    out = ko.run(ko.apply(np.copy), frame)  # outputs are frozen too
    assert not out.image.flags.writeable
