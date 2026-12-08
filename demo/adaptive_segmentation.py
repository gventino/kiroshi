"""A state machine that chooses how to segment each image, instead of a fixed pipeline.

After the PDI pre-processing, the machine measures the lesion's contrast on the saturation channel and
branches:

- low contrast: boost the channel with CLAHE before thresholding;
- otherwise: threshold the channel directly (Otsu outside the vignette);
- if thresholding finds almost nothing: fall back to region growing from the image center.

Guards are plain functions of the frame, so the diagram shows their names and the trace shows the path
each image took. The machine is written to YAML (`machine.yaml`, guards and functions referred to by their
registered names) and the machine that runs is the one built back from that file. The result is compared
with the fixed PDI pipeline on the same images.

Finding (100 validation images): 24 images take the CLAHE path, and it does not change their Dice (0.581
against 0.582); region growing on those images is worse (0.39 to 0.52 depending on the tolerance), and the
fallback never triggers. The machine makes such hypotheses cheap to test without touching the pipeline.

    uv run python demo/adaptive_segmentation.py --limit 100 [--clahe-clip 3]
    KIROSHI_FLAG_REMOVE_HAIR=0 uv run python demo/adaptive_segmentation.py   # flags from the environment
"""

import argparse
import os
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd

import kiroshi as ko
from kiroshi import ops
from kiroshi.errors import InvalidMachineError
from segment_lesions import CHANNEL_SIGMA, pipeline, valid_pixels

LOW_CONTRAST = 40  # saturation difference between the center and the border below which CLAHE is used
MIN_MASK_FRACTION = 0.01  # a mask smaller than 1% of the image counts as "found nothing"
CENTER_FRACTION = 0.25  # side of the central box, as a fraction of the image side
BORDER_FRACTION = 0.1  # width of the border ring
GROW_TOLERANCE = 24


# ---------------------------------------------------------------------------- measures and guards
@ko.register
@ko.step(reads=["extras.channel"], writes=["meta.contrast"])
def measure_contrast(frame: ko.Frame) -> ko.Frame:
    """Median saturation of the central box minus that of the border ring."""
    channel = frame.extra("channel")
    height, width = channel.shape
    center = channel[_band(height, CENTER_FRACTION), _band(width, CENTER_FRACTION)]
    ring = np.ones(channel.shape, bool)
    ring[_inner(height), _inner(width)] = False
    return frame.with_meta(contrast=float(np.median(center)) - float(np.median(channel[ring])))


def _band(size: int, fraction: float) -> slice:
    margin = round(size * (1 - fraction) / 2)
    return slice(margin, size - margin)


def _inner(size: int) -> slice:
    margin = round(size * BORDER_FRACTION)
    return slice(margin, size - margin)


@ko.register_guard
def low_contrast(frame: ko.Frame) -> bool:
    return frame.meta["contrast"] < LOW_CONTRAST


@ko.register_guard
def found_nothing(frame: ko.Frame) -> bool:
    return frame.mask is None or bool(frame.mask.mean() < MIN_MASK_FRACTION)


def grow_from_center(channel: ko.Gray) -> ko.Mask:
    height, width = channel.shape
    return ops.threshold.region_grow(channel, (width // 2, height // 2), GROW_TOLERANCE)


ko.register(grow_from_center)  # plain functions used as `op:` in specs
ko.register(valid_pixels)


# ---------------------------------------------------------------------------- the machine
def adaptive() -> ko.Machine:
    pdi = pipeline(measures=False)
    return ko.Machine(
        name="adaptive",
        nodes={
            "prepare": ko.Pipeline.linear([pdi.nodes["standardize"], pdi.nodes["remove_hair"]], name="prepare"),
            "channel": ko.Pipeline.linear(
                [
                    ko.apply(ops.color.channel, name=ops.color.Channel.SATURATION).on("image", into="extras.channel"),
                    ko.apply(ops.filters.gaussian, sigma=CHANNEL_SIGMA).on("extras.channel"),
                ],
                name="channel",
            ),
            "measure": measure_contrast,
            "boost": ko.apply(ops.histogram.clahe, clip=2.0).on("extras.channel"),
            "threshold": ko.Pipeline.linear(
                [
                    ko.apply(valid_pixels).on("image", into="extras.valid"),
                    ko.apply(ops.threshold.otsu, above=True).on("extras.channel", "extras.valid?", into="mask"),
                ],
                name="threshold",
            ),
            "fallback": ko.apply(grow_from_center).on("extras.channel", into="mask"),
            "refine": pdi.nodes["refine"],
        },
        transitions=[
            ko.Transition("prepare", "channel"),
            ko.Transition("channel", "measure"),
            ko.Transition("measure", "boost", when=low_contrast),
            ko.Transition("measure", "threshold"),
            ko.Transition("boost", "threshold"),
            ko.Transition("threshold", "fallback", when=found_nothing),
            ko.Transition("threshold", "refine"),
            ko.Transition("fallback", "refine"),
        ],
        initial="prepare",
        finals={"refine"},
    )


def show_validation() -> None:
    """Machines are validated when they are built: a typo in a transition fails right away."""
    try:
        ko.Machine(
            name="broken",
            nodes={"a": measure_contrast, "b": measure_contrast},
            transitions=[ko.Transition("a", "c")],
            initial="a",
            finals={"b"},
        )
    except InvalidMachineError as error:
        print(f"invalid machine rejected: {error}\n")


# ---------------------------------------------------------------------------- the demo
PATH_STATES = ("boost", "fallback")


def path_of(trace: ko.Trace) -> str:
    """Which optional states the image went through."""
    taken = [event.name for event in trace.tree().children if event.name in PATH_STATES]
    return "+".join(taken) or "direct"


def compare(samples: list[ko.Sample], machine: ko.Machine, flags: ko.Flags) -> pd.DataFrame:
    fixed = pipeline(measures=False)

    def row(sample: ko.Sample) -> dict[str, object]:
        trace = ko.trace(machine, sample.frame, flags=flags)
        adaptive_frame, fixed_frame = trace.tree().frame, ko.run(fixed, sample.frame, flags=flags)
        return {
            "id": sample.id,
            "path": path_of(trace),
            "contrast": adaptive_frame.meta["contrast"],
            "adaptive": _dice(adaptive_frame),
            "fixed": _dice(fixed_frame),
        }

    return pd.DataFrame(ko.exec.Thread().map(row, samples)).set_index("id")


def _dice(frame: ko.Frame) -> float:
    if frame.reference is None:
        return float("nan")
    mask = frame.mask if frame.mask is not None else np.zeros_like(frame.reference)
    return ko.metrics.dice(mask, frame.reference)


def main() -> None:
    parser = argparse.ArgumentParser(description="Adaptive lesion segmentation with a guarded state machine.")
    data = Path(os.environ.get("ISIC_DATA", Path(__file__).parents[1] / "data"))  # ISIC 2018 folders (demo/README.md)
    parser.add_argument("--images", type=Path, default=data / "ISIC2018_Task1-2_Validation_Input")
    parser.add_argument("--masks", type=Path, default=data / "ISIC2018_Task1_Validation_GroundTruth")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--clahe-clip", type=float, default=2.0)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output" / "adaptive")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    show_validation()
    configured = ko.configure(adaptive(), "boost", clip=args.clahe_clip)  # change a parameter by its path
    assert isinstance(configured, ko.Machine)
    spec = ko.spec_of(configured).save(args.output / "machine.yaml")
    machine = ko.MachineSpec.load(spec).build()  # what runs is the machine described by the YAML file
    (args.output / "machine.mmd").write_text(ko.to_mermaid(machine, deep=False))
    flags = ko.Flags.from_env()  # e.g. KIROSHI_FLAG_REMOVE_HAIR=0
    print(f"flags from the environment: {flags.enabled or 'none'}")

    samples = list(islice(ko.PairedFolder(args.images, args.masks, suffix="_segmentation.png"), args.limit))
    table = compare(samples, machine, flags)
    table.to_csv(args.output / "paths.csv")
    summary = table.groupby("path")[["contrast", "adaptive", "fixed"]].agg(["count", "mean"]).round(3)
    print(summary.drop(columns=[("adaptive", "count"), ("fixed", "count")]).to_string())
    print(f"\nmean Dice: adaptive {table['adaptive'].mean():.4f} | fixed PDI pipeline {table['fixed'].mean():.4f}")
    print(f"outputs in {args.output}")


if __name__ == "__main__":
    main()
