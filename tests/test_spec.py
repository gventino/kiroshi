from collections.abc import Mapping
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


def keep_input(base: ko.Frame, results: Mapping[str, ko.Frame]) -> ko.Frame:
    return base


def test_unsupported_nodes_and_unknown_ops() -> None:
    @ko.step
    def unregistered(frame: ko.Frame) -> ko.Frame:
        return frame

    with pytest.raises(ValueError, match="not registered"):
        ko.PipelineSpec.from_node(ko.Pipeline.linear([unregistered]))
    with pytest.raises(ValueError, match="unregistered merge"):
        ko.PipelineSpec.from_node(ko.Pipeline.linear([ko.Parallel({"a": area}, merge=keep_input)]))
    with pytest.raises(ValueError, match="unknown op"):
        ko.StepSpec(op="ops.filters.nope").build()
    with pytest.raises(ValueError, match="MachineSpec"):
        branching = ko.Machine(
            name="b",
            nodes={"a": area, "b": area},
            transitions=[ko.Transition("a", "b", when=lambda f: True)],
            initial="a",
            finals={"b"},
        )
        ko.PipelineSpec.from_node(branching)


PARALLEL_YAML = """
name: shape
steps:
  - {op: ops.threshold.otsu, args: {above: false}, into: mask}
  - {op: ops.contour.find, inputs: [mask], into: contour}
  - parallel: measures
    merge: strict
    flag: measure
    branches:
      hull: {op: ops.contour.convex_hull, inputs: [contour], into: extras.hull}
      size:
        steps:
          - {op: ops.contour.area, inputs: [contour], into: meta.area}
          - {op: ops.contour.perimeter, inputs: [contour], into: meta.perimeter}
"""


def gray_frame() -> ko.Frame:
    return ko.Frame(image=ops.color.to_gray(frame_with_disk().image))


def test_parallel_blocks_build_and_run() -> None:
    pipeline = ko.PipelineSpec.from_yaml(PARALLEL_YAML).build()
    measures = pipeline.nodes["measures"]
    assert isinstance(measures, ko.Parallel) and measures.flag == "measure"
    size = measures.branches["size"]
    assert isinstance(size, ko.Machine) and size.name == "size"  # sub-pipeline named after its branch
    result = ko.run(pipeline, gray_frame(), executor=ko.exec.Thread())
    assert result.meta["area"] > 0 and result.meta["perimeter"] > 0 and "hull" in result.extras
    assert "area" not in ko.run(pipeline, gray_frame(), flags={"measure": False}).meta


def test_parallel_blocks_round_trip() -> None:
    spec = ko.PipelineSpec.from_yaml(PARALLEL_YAML)
    again = ko.PipelineSpec.from_node(spec.build())
    assert again == spec.model_copy(update={"name": "shape"})
    assert ko.PipelineSpec.from_yaml(again.to_yaml()) == again
    block = again.steps[2]
    assert isinstance(block, ko.ParallelSpec) and block.branches["size"].name is None  # type: ignore[union-attr]


def test_merge_policies_are_kept() -> None:
    for policy in ("last_wins", "namespaced"):
        parallel = ko.Parallel({"a": area}, name="p", merge=getattr(ko.merge, policy))
        spec = ko.PipelineSpec.from_node(ko.Pipeline.linear([parallel], name="q"))
        rebuilt = spec.build().nodes["p"]
        assert isinstance(rebuilt, ko.Parallel) and rebuilt.merge is getattr(ko.merge, policy)


@ko.register_guard
def is_dark(frame: ko.Frame) -> bool:
    gray = frame.extras["gray"]
    return float(np.mean(gray)) < 128


def halve(image: ko.Image) -> ko.Image:
    return image // 2


ko.register(halve)

MACHINE = """
machine: adaptive
initial: measure
finals: [dark, light]
states:
  measure: {op: ops.color.to_gray, into: extras.gray}
  dark:
    steps:
      - {op: halve, inputs: [extras.gray]}
      - {op: ops.threshold.otsu, inputs: [extras.gray], into: mask}
  light: {op: ops.threshold.otsu, args: {above: false}, inputs: [extras.gray], into: mask}
transitions:
  - {from: measure, to: dark, when: is_dark}
  - {from: measure, to: light}
"""


def test_machines_with_registered_guards_and_functions(tmp_path: Path) -> None:
    machine = ko.MachineSpec.from_yaml(MACHINE).build()
    assert machine.transitions[0].when is is_dark and machine.nodes["dark"].name == "dark"
    dark = ko.Frame(image=np.full((8, 8, 3), 40, np.uint8))
    assert ko.trace(machine, dark).tree().children[-1].name == "dark"
    again = ko.MachineSpec.load(ko.spec_of(machine).save(tmp_path / "m.yaml"))
    assert again == ko.MachineSpec.from_yaml(MACHINE)
    assert "from: measure" in again.to_yaml() and "op: halve" in again.to_yaml()
    inside = ko.PipelineSpec.from_node(ko.Pipeline.linear([machine], name="outer"))
    assert isinstance(inside.steps[0], ko.MachineSpec)


def test_unknown_or_unregistered_guards_and_merges() -> None:
    with pytest.raises(ValueError, match="unknown guard 'nope'"):
        ko.MachineSpec.from_yaml(MACHINE.replace("is_dark", "nope")).build()
    with pytest.raises(ValueError, match="unknown merge"):
        ko.ParallelSpec(parallel="p", merge="nope", branches={"a": ko.StepSpec(op="ops.color.to_gray")}).build()
    ko.register_merge(keep_input)
    block = ko.ParallelSpec.from_node(ko.Parallel({"a": area}, merge=keep_input))
    assert block.merge == "keep_input" and block.build().merge is keep_input
    unregistered = ko.Machine(
        name="m",
        nodes={"a": area, "b": area},
        transitions=[ko.Transition("a", "b", when=lambda f: True), ko.Transition("a", "b")],
        initial="a",
        finals={"b"},
    )
    with pytest.raises(ValueError, match="not registered"):
        ko.spec_of(unregistered)
