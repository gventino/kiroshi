"""Small steps and machines shared by the tests."""

import numpy as np

import kiroshi as ko


def blank(height: int = 4, width: int = 6) -> ko.Frame:
    return ko.Frame(image=np.zeros((height, width, 3), np.uint8))


@ko.step
def increment(frame: ko.Frame) -> ko.Frame:
    """Adds 1 to meta["n"]: makes the execution order visible."""
    return frame.with_meta(n=frame.meta.get("n", 0) + 1)


@ko.step
def threshold_meta(frame: ko.Frame) -> ko.Frame:
    return frame.with_meta(threshold=10)


@ko.step
def channel_extra(frame: ko.Frame) -> ko.Frame:
    return frame.with_extra("channel", np.ones(frame.image.shape[:2]))


@ko.step
def other_threshold(frame: ko.Frame) -> ko.Frame:
    return frame.with_meta(threshold=99)


@ko.step
def segment(frame: ko.Frame) -> ko.Frame:
    return frame.replace(mask=np.ones(frame.image.shape[:2], bool))


@ko.step
def mark_low(frame: ko.Frame) -> ko.Frame:
    return frame.with_meta(branch="low")


@ko.step
def mark_high(frame: ko.Frame) -> ko.Frame:
    return frame.with_meta(branch="high")


def is_low(frame: ko.Frame) -> bool:
    return frame.meta["n"] < 2


def branching() -> ko.Machine:
    return ko.Machine(
        name="branching",
        nodes={"count": increment, "low": mark_low, "high": mark_high},
        transitions=[
            ko.Transition("count", "low", when=is_low),
            ko.Transition("count", "high"),
        ],
        initial="count",
        finals={"low", "high"},
    )
