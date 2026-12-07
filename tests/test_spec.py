from pathlib import Path
from typing import Annotated

import numpy as np
import pytest
from pydantic import Field

import kiroshi as ko
from kiroshi import ops
from shapes import frame_with_disk

YAML = """
name: segment
flags: {smooth: false}
steps:
  - {op: ops.color.channel, args: {name: saturation}, into: extras.s}
  - {op: ops.filters.gaussian, args: {sigma: 2}, inputs: [extras.s], flag: smooth}
  - {op: ops.threshold.otsu, inputs: [extras.s], into: mask}
  - name: refine
    steps:
      - {op: ops.morph.closing, args: {size: 5, shape: ellipse}, inputs: [mask]}
      - {op: ops.regions.fill_holes, inputs: [mask]}
  - {op: "kiroshi.ops.contour:find", inputs: [mask], into: contour}
"""


class Area(ko.Params):
    scale: Annotated[float, Field(gt=0)] = 1.0


@ko.register
@ko.step(params=Area)
def area(frame: ko.Frame, p: Area) -> ko.Frame:
    return frame.with_meta(area=float(frame.mask.sum()) * p.scale if frame.mask is not None else 0.0)


def test_yaml_builds_a_working_pipeline() -> None:
    spec = ko.PipelineSpec.from_yaml(YAML)
    pipeline = spec.build()
    assert list(pipeline.nodes) == ["channel", "gaussian", "otsu", "refine", "find"]
    result = ko.run(pipeline, frame_with_disk(), flags=spec.flags)
    assert result.mask is not None and result.contour is not None
    assert ko.flags_of(pipeline) == {"smooth": [("segment", "gaussian")]}


def test_spec_round_trips_through_yaml_and_json(tmp_path: Path) -> None:
    pipeline = ko.PipelineSpec.from_yaml(YAML).build()
    spec = ko.PipelineSpec.from_node(pipeline)
    for suffix in (".yaml", ".json"):
        loaded = ko.PipelineSpec.load(spec.save(tmp_path / f"pipeline{suffix}"))
        assert loaded == spec
    rebuilt = spec.build()
    frame = frame_with_disk()
    assert np.array_equal(ko.run(rebuilt, frame).mask, ko.run(pipeline, frame).mask)  # pyright: ignore[reportArgumentType]


def test_enum_arguments_are_written_as_strings() -> None:
    step = ko.apply(ops.morph.closing, size=5, shape=ops.morph.Shape.CROSS).on("mask")
    text = ko.PipelineSpec.from_node(ko.Pipeline.linear([step], name="p")).to_yaml()
    assert "shape: cross" in text and "op: ops.morph.closing" in text


def test_registered_steps_with_parameters() -> None:
    pipeline = ko.Pipeline.linear(
        [ko.apply(ops.threshold.otsu, above=False).on("image", into="mask"), area.configure(scale=2.0)]
    )
    spec = ko.PipelineSpec.from_node(pipeline)
    assert spec.steps[1] == ko.StepSpec(op="area", args={"scale": 2.0})
    gray = ops.color.to_gray(frame_with_disk().image)
    result = ko.run(spec.build(), ko.Frame(image=gray))
    assert result.meta["area"] == pytest.approx(2.0 * float(result.mask.sum()))  # pyright: ignore[reportOptionalMemberAccess]


def test_unsupported_nodes_and_unknown_ops() -> None:
    @ko.step
    def unregistered(frame: ko.Frame) -> ko.Frame:
        return frame

    with pytest.raises(ValueError, match="not registered"):
        ko.PipelineSpec.from_node(ko.Pipeline.linear([unregistered]))
    with pytest.raises(ValueError, match="cannot be described"):
        ko.PipelineSpec.from_node(ko.Pipeline.linear([ko.Parallel({"a": area})]))
    with pytest.raises(ValueError, match="unknown op"):
        ko.StepSpec(op="ops.filters.nope").build()
    with pytest.raises(ValueError, match="linear"):
        branching = ko.Machine(
            name="b",
            nodes={"a": area, "b": area},
            transitions=[ko.Transition("a", "b", when=lambda f: True)],
            initial="a",
            finals={"b"},
        )
        ko.PipelineSpec.from_node(branching)
