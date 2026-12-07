import io
import pickle

import numpy as np
import pytest

import kiroshi as ko
from kiroshi import ops
from kiroshi.errors import StepError, WiringError
from steps import blank, increment

to_gray = ko.apply(ops.color.to_gray).on("image", into="extras.gray")
smooth = ko.apply(ops.filters.gaussian, sigma=1.0).on("extras.gray").with_flag("smooth")
otsu = ko.apply(ops.threshold.otsu).on("extras.gray", into="mask")
closing = ko.apply(ops.morph.closing, size=3).on("mask")


@ko.step(reads=["mask"], writes=["meta.area"])
def area(frame: ko.Frame) -> ko.Frame:
    return frame.with_meta(area=int(frame.mask.sum()) if frame.mask is not None else 0)


def test_a_well_wired_pipeline_passes() -> None:
    pipeline = ko.Pipeline.linear([to_gray, smooth, otsu, closing, area], name="p")
    assert ko.check(pipeline, blank()) is None
    assert ko.wiring.problems(pipeline, ["image"]) == []


def test_reading_something_nothing_wrote_is_reported() -> None:
    pipeline = ko.Pipeline.linear([closing, to_gray, area], name="p")
    with pytest.raises(WiringError) as failure:
        ko.check(pipeline, blank())
    # only the first read fails: `closing` writes `mask`, so `area` has it afterwards
    assert failure.value.problems == ["'p / closing' reads 'mask', which nothing writes before it"]
    assert ko.check(pipeline, blank().replace(mask=np.ones((4, 6), bool))) is None  # provided by the input


def test_flags_switch_writers_off() -> None:
    pipeline = ko.Pipeline.linear([to_gray.with_flag("gray"), otsu], name="p")
    assert ko.check(pipeline, blank()) is None
    with pytest.raises(WiringError, match=r"extras\.gray"):
        ko.check(pipeline, blank(), ko.Flags(enabled={"gray": False}))
    with pytest.raises(WiringError):
        ko.run(pipeline, blank(), flags={"gray": False})  # ko.run checks before running


def test_optional_inputs_are_not_required() -> None:
    threshold = ko.apply(ops.threshold.otsu).on("extras.gray", "extras.valid?", into="mask")
    assert ko.check(ko.Pipeline.linear([to_gray, threshold]), blank()) is None


def always(frame: ko.Frame) -> bool:
    return True


def never(frame: ko.Frame) -> bool:
    return False


def test_every_path_of_a_machine_must_provide_the_inputs() -> None:
    machine = ko.Machine(
        name="m",
        nodes={"gray": to_gray, "threshold": otsu, "skip": increment, "close": closing},
        transitions=[
            ko.Transition("gray", "threshold", when=always),
            ko.Transition("gray", "skip"),
            ko.Transition("threshold", "close"),
            ko.Transition("skip", "close"),
        ],
        initial="gray",
        finals={"close"},
    )
    # `increment` does not declare what it writes, so the analysis cannot tell: no false alarm
    assert ko.check(machine, blank()) is None
    declared = ko.replace_node(machine, "skip", ko.apply(ops.color.to_gray).on("image", into="extras.other"))
    with pytest.raises(WiringError, match="'m / close' reads 'mask'"):
        ko.check(declared, blank())


def test_loops_are_analysed_until_stable() -> None:
    machine = ko.Machine(
        name="loop",
        nodes={"gray": to_gray, "threshold": otsu, "close": closing},
        transitions=[
            ko.Transition("gray", "threshold"),
            ko.Transition("threshold", "close"),
            ko.Transition("close", "threshold", when=never),
        ],
        initial="gray",
        finals={"close"},
    )
    assert ko.check(machine, blank()) is None


def test_parallel_branches_and_namespaced_names() -> None:
    gray_a = ko.apply(ops.color.to_gray).on("image", into="extras.gray")
    gray_b = ko.apply(ops.color.to_gray).on("image", into="extras.gray")
    reads_a = ko.apply(ops.threshold.otsu).on("extras.a.gray", into="mask")
    both = ko.Parallel({"a": gray_a, "b": gray_b}, merge=ko.merge.namespaced)
    assert ko.check(ko.Pipeline.linear([ko.Parallel({"a": gray_a}), otsu], name="p"), blank()) is None
    assert ko.check(ko.Pipeline.linear([both, reads_a], name="q"), blank()) is None
    with pytest.raises(WiringError, match=r"extras\.gray"):  # renamed to extras.a.gray and extras.b.gray
        ko.check(ko.Pipeline.linear([both, otsu], name="r"), blank())


def test_batches_and_experiments_check_first() -> None:
    broken = ko.Pipeline.linear([closing], name="p")
    samples = [ko.Sample(id="a", frame=blank())]
    with pytest.raises(WiringError):
        ko.run_batch(broken, samples)
    with pytest.raises(WiringError):
        ko.Experiment(broken, [ko.experiments.baseline()]).run(samples)


def test_progress_line() -> None:
    stream = io.StringIO()
    progress = ko.Progress(3, "work", stream)
    for _ in range(3):
        progress()
    assert stream.getvalue().endswith("\n") and "work: 3/3" in stream.getvalue()


def test_trace_batch_returns_traces_from_processes() -> None:
    samples = [ko.Sample(id=str(i), frame=blank().with_meta(n=i)) for i in range(3)]
    pipeline = ko.Pipeline.linear([increment, increment], name="p")
    traces = ko.trace_batch(pipeline, samples, executor=ko.exec.Process(workers=2))
    assert [trace.tree().frame.meta["n"] for trace in traces] == [2, 3, 4]
    assert [event.path for event in traces[0].flat()] == [("p",), ("p", "increment"), ("p", "increment_2")]


def test_step_errors_cross_process_boundaries() -> None:
    error = pickle.loads(pickle.dumps(StepError("step 'a' failed", ("p", "a"))))
    assert str(error) == "step 'a' failed" and error.path == ("p", "a")
