import pytest

import kiroshi as ko
from steps import channel_extra, increment, threshold_meta


def test_trace_is_hierarchical_and_ordered(frame: ko.Frame) -> None:
    inner = ko.Pipeline.linear([increment, increment], name="inner")
    pipeline = ko.Pipeline.linear([increment, inner], name="outer")
    trace = ko.trace(pipeline, frame)
    assert [event.path for event in trace.flat()] == [
        ("outer",),
        ("outer", "increment"),
        ("outer", "inner"),
        ("outer", "inner", "increment"),
        ("outer", "inner", "increment_2"),
    ]
    assert [event.frame.meta["n"] for event in trace.leaves()] == [1, 2, 3]
    assert trace.tree().frame.meta["n"] == 3 and trace.tree().seconds >= 0


def test_skipped_nodes_are_recorded(frame: ko.Frame) -> None:
    pipeline = ko.Pipeline.linear([increment.with_flag("off"), increment], name="p")
    events = ko.trace(pipeline, frame, flags={"off": False}).tree().children
    assert [(event.name, event.skipped) for event in events] == [("increment", True), ("increment_2", False)]
    assert events[0].frame is frame


@pytest.mark.parametrize("executor", [ko.exec.Serial(), ko.exec.Thread(workers=2)])
def test_parallel_branches_are_children_of_the_parallel_node(frame: ko.Frame, executor: ko.exec.Executor) -> None:
    pipeline = ko.Pipeline.linear([ko.Parallel({"a": threshold_meta, "b": channel_extra}, name="both")], name="p")
    both = ko.trace(pipeline, frame, executor=executor).tree().children[0]
    assert both.name == "both"
    assert sorted(child.path for child in both.children) == [("p", "both", "a"), ("p", "both", "b")]


def test_trace_with_several_runs_has_several_roots(frame: ko.Frame) -> None:
    recorder = ko.Trace()
    ko.run(increment, frame, observers=[recorder])
    ko.run(increment, frame, observers=[recorder])
    assert len(recorder.roots) == 2
    with pytest.raises(ValueError, match="2 roots"):
        recorder.tree()
