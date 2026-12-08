"""ABCD lesion features computed in a parallel block, on top of the PDI segmentation.

Dermatologists summarise a lesion with the ABCD rule: Asymmetry, Border irregularity, Color variety and
Diameter. Each feature only reads the segmented lesion, so they are independent branches of one
`ko.Parallel` block. Every branch writes its own `meta` keys, so the default `strict` merge never conflicts
(and would raise `MergeConflictError` if two branches ever wrote the same key).

    uv run python demo/lesion_features.py --images <ISIC images> --masks <ISIC ground truth> --limit 12

Outputs (in --output): the pipeline diagram and YAML spec (with the parallel block), the trace of the first
image, and the features of every image (`features.csv`).
"""

import argparse
import os
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

import kiroshi as ko
from kiroshi import ops
from segment_lesions import CONTOUR_POINTS, SHAPE_MEASURES, asymmetry, irregularity, pipeline

# The six colors of the dermoscopy ABCD rule (RGB), and the share of the lesion a color needs to count.
REFERENCE_COLORS = {
    "white": (255, 255, 255),
    "red": (200, 40, 40),
    "light_brown": (180, 120, 80),
    "dark_brown": (90, 50, 30),
    "blue_gray": (90, 110, 140),
    "black": (20, 20, 20),
}
MIN_COLOR_SHARE = 0.05


# ---------------------------------------------------------------------------- one step per feature
@ko.register
@ko.step(reads=["mask"], writes=["meta.asymmetry"])
def asymmetry_feature(frame: ko.Frame) -> ko.Frame:
    """A: mean 1 - IoU between the lesion and its mirror images across its principal axes."""
    return frame if frame.mask is None else frame.with_meta(asymmetry=asymmetry(frame.mask))


@ko.register
@ko.step(reads=["extras.border"], writes=SHAPE_MEASURES)
def border_feature(frame: ko.Frame) -> ko.Frame:
    """B: compactness, solidity, convexity and high-frequency energy of the resampled contour."""
    points = frame.extras.get("border")
    return frame if points is None else frame.with_meta(**irregularity(points))


@ko.register
@ko.step(reads=["image", "mask"], writes=["meta.colors", "meta.palette"])
def color_feature(frame: ko.Frame) -> ko.Frame:
    """C: how many of the six reference colors cover at least 5% of the lesion."""
    if frame.mask is None or not frame.mask.any():
        return frame
    pixels = frame.image[frame.mask].astype(np.float32)
    palette = np.array(list(REFERENCE_COLORS.values()), np.float32)
    nearest = np.argmin(np.linalg.norm(pixels[:, None, :] - palette[None], axis=2), axis=1)
    shares = np.bincount(nearest, minlength=len(palette)) / len(nearest)
    present = [name for name, share in zip(REFERENCE_COLORS, shares, strict=True) if share >= MIN_COLOR_SHARE]
    return frame.with_meta(colors=len(present), palette="+".join(present))


@ko.register
@ko.step(reads=["mask"], writes=["meta.diameter"])
def diameter_feature(frame: ko.Frame) -> ko.Frame:
    """D: major axis of the lesion's equivalent ellipse, in pixels of the standardized image."""
    return (
        frame
        if frame.mask is None or not frame.mask.any()
        else frame.with_meta(diameter=ops.regions.moments(frame.mask).axes[0])
    )


def features() -> ko.Parallel:
    """The ABCD block. The border branch is itself a small pipeline: resample the contour, then measure it."""
    border = ko.Pipeline.linear(
        [ko.apply(ops.contour.resample, points=CONTOUR_POINTS).on("contour", into="extras.border"), border_feature],
        name="border",
    )
    return ko.Parallel(
        {"asymmetry": asymmetry_feature, "border": border, "color": color_feature, "diameter": diameter_feature},
        name="abcd",
        flag="features",
    )


def analysis() -> ko.Machine:
    return ko.Pipeline.linear([pipeline(measures=False), features()], name="lesion_analysis")


# ---------------------------------------------------------------------------- the demo
COLUMNS = ["asymmetry", "compactness", "solidity", "convexity", "hf_energy", "colors", "palette", "diameter"]


def describe(analyzer: ko.Machine, output: Path) -> None:
    """Diagram and YAML spec; the spec is loaded back and must describe the same pipeline."""
    (output / "pipeline.mmd").write_text(ko.to_mermaid(analyzer))
    spec = ko.PipelineSpec.from_node(analyzer)
    loaded = ko.PipelineSpec.load(spec.save(output / "pipeline.yaml"))
    assert ko.PipelineSpec.from_node(loaded.build()) == spec, "the YAML spec does not round-trip"


def show_trace(analyzer: ko.Machine, sample: ko.Sample) -> None:
    """Prints the ABCD block of one image's trace: the branches are children of the parallel node."""
    trace = ko.trace(analyzer, sample.frame, executor=ko.exec.Thread())
    block = next(event for event in trace.flat() if event.name == "abcd")
    print(f"trace of {sample.id}: parallel block '{block.name}' took {block.seconds * 1000:.1f} ms")
    for branch in block.children:
        steps = [child.name for child in branch.children] or [branch.name]
        print(f"  branch {branch.name:<9} {branch.seconds * 1000:6.1f} ms  steps: {', '.join(steps)}")


def feature_table(analyzer: ko.Machine, samples: list[ko.Sample], executor: ko.exec.Executor) -> pd.DataFrame:
    return ko.tables.of_results(ko.run_batch(analyzer, samples, executor=executor), meta=COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description="ABCD lesion features in a parallel block, with kiroshi.")
    data = Path(os.environ.get("ISIC_DATA", Path(__file__).parents[1] / "data"))  # ISIC 2018 folders (demo/README.md)
    parser.add_argument("--images", type=Path, default=data / "ISIC2018_Task1-2_Validation_Input")
    parser.add_argument("--masks", type=Path, default=data / "ISIC2018_Task1_Validation_GroundTruth")
    parser.add_argument("--limit", type=int, default=12, help="number of images")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output" / "features")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    analyzer = analysis()
    samples = list(islice(ko.PairedFolder(args.images, args.masks, suffix="_segmentation.png"), args.limit))
    describe(analyzer, args.output)
    show_trace(analyzer, samples[0])

    start = perf_counter()
    table = feature_table(analyzer, samples, ko.exec.Thread())
    print(f"\n{len(samples)} images in {perf_counter() - start:.1f} s (images in parallel threads)\n")
    print(table.round(3).to_string())
    table.to_csv(args.output / "features.csv")

    skipped = ko.run(analyzer, samples[0].frame, flags={"features": False})
    print(f"\nwith the 'features' flag off, no feature is computed: {sorted(set(COLUMNS) & set(skipped.meta))}")
    print(f"outputs in {args.output}")


if __name__ == "__main__":
    main()
