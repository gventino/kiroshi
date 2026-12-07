import numpy as np
import pytest
from pydantic import ValidationError

import kiroshi as ko
from steps import increment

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
    with ko.context(validate_frames=True), pytest.raises(ValidationError):
        ko.run(breaks_mask, frame)


def test_flags_of_lists_nested_flags() -> None:
    inner = ko.Pipeline.linear([counted], name="inner", flag="inner")
    pipeline = ko.Pipeline.linear([counted, inner], name="outer")
    assert ko.flags_of(pipeline) == {
        "count": [("outer", "increment"), ("outer", "inner", "increment")],
        "inner": [("outer", "inner")],
    }
