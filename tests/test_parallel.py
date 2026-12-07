import threading

import numpy as np
import pytest

import kiroshi as ko
from kiroshi.errors import MergeConflictError
from steps import channel_extra, increment, other_threshold, segment, threshold_meta


def test_strict_merge_combines_disjoint_writes(frame: ko.Frame) -> None:
    both = ko.Parallel({"meta": threshold_meta, "extra": channel_extra, "mask": segment})(frame)
    assert both.meta == {"threshold": 10}
    assert both.extra("channel").shape == (4, 6) and both.mask is not None


def test_strict_merge_fails_on_conflicts(frame: ko.Frame) -> None:
    with pytest.raises(MergeConflictError, match=r"'meta\.threshold'"):
        ko.Parallel({"a": threshold_meta, "b": other_threshold})(frame)


def test_last_wins_and_namespaced(frame: ko.Frame) -> None:
    branches = {"a": threshold_meta, "b": other_threshold}
    assert ko.Parallel(branches, merge=ko.merge.last_wins)(frame).meta == {"threshold": 99}
    assert ko.Parallel(branches, merge=ko.merge.namespaced)(frame).meta == {"a.threshold": 10, "b.threshold": 99}


def test_merged_mask_drops_a_stale_contour(frame: ko.Frame) -> None:
    with_contour = frame.replace(contour=np.zeros((3, 2)))
    assert ko.Parallel({"mask": segment, "meta": threshold_meta})(with_contour).contour is None


def test_branches_receive_the_same_input(frame: ko.Frame) -> None:
    result = ko.Parallel({"a": increment, "b": threshold_meta})(frame.with_meta(n=5))
    assert result.meta == {"n": 6, "threshold": 10}


def test_thread_executor_runs_branches_concurrently(frame: ko.Frame) -> None:
    barrier = threading.Barrier(2, timeout=5)

    @ko.step
    def wait_a(frame: ko.Frame) -> ko.Frame:
        barrier.wait()
        return frame.with_meta(a=True)

    @ko.step
    def wait_b(frame: ko.Frame) -> ko.Frame:
        barrier.wait()
        return frame.with_meta(b=True)

    parallel = ko.Parallel({"a": wait_a, "b": wait_b})
    result = ko.run(parallel, frame, executor=ko.exec.Thread(workers=2))
    assert result.meta == {"a": True, "b": True}


def test_flags_reach_threaded_branches(frame: ko.Frame) -> None:
    parallel = ko.Parallel({"a": threshold_meta.with_flag("t"), "b": channel_extra})
    result = ko.run(parallel, frame, flags={"t": False}, executor=ko.exec.Thread())
    assert result.meta == {} and "channel" in result.extras
