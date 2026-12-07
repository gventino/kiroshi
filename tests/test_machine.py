import pytest
from hypothesis import given
from hypothesis import strategies as st

import kiroshi as ko
from kiroshi.errors import InvalidMachineError, NoTransitionError, StepLimitError
from steps import blank, branching, increment, is_low, mark_high, mark_low


def test_linear_runs_in_order_and_renames_duplicates(frame: ko.Frame) -> None:
    pipeline = ko.Pipeline.linear([increment, increment, increment], name="three")
    assert list(pipeline.nodes) == ["increment", "increment_2", "increment_3"]
    assert pipeline(frame).meta["n"] == 3


@given(st.integers(min_value=1, max_value=20))
def test_linear_of_n_increments_counts_n(n: int) -> None:
    assert ko.Pipeline.linear([increment] * n)(blank()).meta["n"] == n


def test_empty_linear_is_invalid() -> None:
    with pytest.raises(InvalidMachineError, match="no nodes"):
        ko.Pipeline.linear([])


def test_first_guard_that_holds_wins(frame: ko.Frame) -> None:
    assert branching()(frame).meta["branch"] == "low"
    assert branching()(frame.with_meta(n=5)).meta["branch"] == "high"


def test_guard_labels() -> None:
    transitions = branching().transitions
    assert [t.label for t in transitions] == ["is_low", ""]
    assert ko.Transition("a", "b", when=lambda f: True).label == "when"


def test_no_transition_holds(frame: ko.Frame) -> None:
    machine = ko.Machine(
        name="stuck",
        nodes={"count": increment, "end": increment},
        transitions=[ko.Transition("count", "end", when=lambda f: False)],
        initial="count",
        finals={"end"},
    )
    with pytest.raises(NoTransitionError, match="'count'"):
        machine(frame)


def test_step_limit_stops_cycles(frame: ko.Frame) -> None:
    looping = ko.Machine(
        name="loop",
        nodes={"count": increment, "end": increment},
        transitions=[
            ko.Transition("count", "end", when=lambda f: f.meta["n"] > 1_000),
            ko.Transition("count", "count"),
        ],
        initial="count",
        finals={"end"},
        step_limit=50,
    )
    with pytest.raises(StepLimitError, match="50"):
        looping(frame)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"initial": "missing"}, "unknown states"),
        ({"nodes": {"count": increment, "low": mark_low, "high": mark_high, "orphan": increment}}, "unreachable"),
        ({"finals": {"low"}}, "never reach a final"),
        ({"transitions": [ko.Transition("count", "high"), ko.Transition("count", "low", when=is_low)]}, "never taken"),
    ],
)
def test_invalid_structures_are_rejected(changes: dict[str, object], message: str) -> None:
    with pytest.raises(InvalidMachineError, match=message):
        ko.Machine.model_validate({**dict(branching()), **changes})


def test_replace_node_keeps_structure(frame: ko.Frame) -> None:
    swapped = ko.replace_node(branching(), "low", mark_high)
    assert swapped(frame).meta["branch"] == "high"
    with pytest.raises(KeyError):
        ko.replace_node(branching(), "nope", mark_high)


def test_machines_nest(frame: ko.Frame) -> None:
    inner = ko.Pipeline.linear([increment, increment], name="inner")
    outer = ko.Pipeline.linear([increment, inner, branching()], name="outer")
    result = outer(frame)
    assert result.meta == {"n": 4, "branch": "high"}
