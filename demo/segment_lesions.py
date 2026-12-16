"""Skin lesion segmentation with classic image processing, rebuilt with kiroshi.

This is the final pipeline of the PDI project (ISIC 2018, Task 1): hair removal, Otsu thresholding on
the saturation channel, morphological refinement, region selection and Fourier contour smoothing.
Every optional step has a feature flag, so the script can also run the "remove one step" ablation.

    uv run python demo/segment_lesions.py --images <ISIC images> --masks <ISIC ground truth> --limit 12

Outputs (in --output): the pipeline diagram and YAML spec, a step-by-step figure and GIF of the first
image, the per-image results, the ablation table and figure, and optionally the predicted masks.
`--original-size` scores the masks against the references at the images' original size instead of the
standardized 1024 px (the prediction is resized back), which is how ISIC reports its metrics.
"""

import argparse
import os
from collections.abc import Sequence
from itertools import islice
from pathlib import Path
from typing import Annotated

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from pydantic import Field

import kiroshi as ko
from kiroshi import ops
from kiroshi.ops.color import Channel
from kiroshi.ops.inpaint import Method
from kiroshi.ops.morph import Shape

# Part 1: pre-processing (hair removal)
LONGEST_SIDE = 1024
HAIR_ELEMENT = 9  # black-hat structuring element (rectangle)
HAIR_THRESHOLD = 40
HAIR_DILATION = 3
INPAINT_RADIUS = 1
# Part 2: segmentation
CHANNEL_SIGMA = 8.0
VIGNETTE_LEVEL = 20  # gray level up to which a dark region touching the border is vignette
VIGNETTE_DILATION = 31  # 2 * 15 + 1
MIN_VALID_FRACTION = 0.05  # below this, the vignette exclusion is ignored
# Part 3: post-processing
REFINE_ELEMENT = 9  # opening and closing (ellipse)
MIN_REGION_FRACTION = 0.1  # candidate regions must have 10% of the largest one's area
CONTOUR_POINTS = 512
HARMONICS = 8
HIGH_FREQUENCY_FROM = 8

FLAGS = (
    "remove_hair",
    "smooth_channel",
    "exclude_vignette",
    "opening",
    "closing",
    "fill_holes",
    "select_region",
    "smooth_contour",
)


# ---------------------------------------------------------------------------- steps not covered by ko.ops
class Standardize(ko.Params):
    longest: Annotated[int, Field(gt=0)] = LONGEST_SIDE


@ko.register
@ko.step(params=Standardize, reads=["image"], writes=["image", "reference"])
def standardize(frame: ko.Frame, p: Standardize) -> ko.Frame:
    """Longest side to `p.longest` pixels, for the image and its reference alike."""
    image = ops.geometry.standardize(frame.image, p.longest)
    reference = (
        None if frame.reference is None else ops.geometry.resize(frame.reference, (image.shape[1], image.shape[0]))
    )
    return frame.replace(image=image, reference=reference)


def valid_pixels(image: ko.Image) -> ko.Mask:
    """Everything but the dermatoscope's dark vignette (dark regions touching the border, slightly dilated)."""
    dark = ops.color.to_gray(image) <= VIGNETTE_LEVEL
    valid = ~ops.morph.dilate(ops.regions.touching_border(dark), VIGNETTE_DILATION, Shape.ELLIPSE)
    return valid if valid.mean() >= MIN_VALID_FRACTION else np.ones_like(valid)


@ko.register
@ko.step(reads=["contour"], writes=["mask", "contour"])
def smooth_contour(frame: ko.Frame) -> ko.Frame:
    """Fourier descriptors: the contour resampled to 512 points keeps only the 8 lowest harmonics."""
    if frame.contour is None:
        return frame
    contour = ops.contour.smooth_fourier(ops.contour.resample(frame.contour, CONTOUR_POINTS), HARMONICS)
    return frame.replace(mask=ops.contour.to_mask(contour, frame.image.shape), contour=contour)


SHAPE_MEASURES = ["meta.compactness", "meta.solidity", "meta.convexity", "meta.hf_energy"]


@ko.register
@ko.step(reads=["contour", "mask"], writes=[*SHAPE_MEASURES, "meta.asymmetry"])
def measure(frame: ko.Frame) -> ko.Frame:
    """Border irregularity (compactness, solidity, convexity, high-frequency energy) and asymmetry."""
    if frame.contour is None or frame.mask is None:
        return frame
    return frame.with_meta(**irregularity(frame.contour), asymmetry=asymmetry(frame.mask))


def irregularity(contour: ko.Contour) -> dict[str, float]:
    area, perimeter = ops.contour.area(contour), ops.contour.perimeter(contour)
    hull = ops.contour.convex_hull(contour)
    points = ops.contour.resample(contour, CONTOUR_POINTS)  # equally spaced, so harmonics are comparable
    spectrum = np.abs(np.fft.fft(points[:, 0] + 1j * points[:, 1])) ** 2
    harmonic = np.abs(np.fft.fftfreq(len(points), d=1 / len(points)))
    return {
        "compactness": perimeter**2 / (4 * np.pi * area),
        "solidity": area / ops.contour.area(hull),
        "convexity": ops.contour.perimeter(hull) / perimeter,
        "hf_energy": float(spectrum[harmonic >= HIGH_FREQUENCY_FROM].sum() / spectrum[harmonic > 0].sum()),
    }


def asymmetry(mask: ko.Mask) -> float:
    """Mean of 1 - IoU between the lesion and its mirror images across its two principal axes."""
    aligned = ops.regions.align(mask)
    return (jaccard_distance(aligned, aligned[::-1]) + jaccard_distance(aligned, aligned[:, ::-1])) / 2


def jaccard_distance(a: ko.Mask, b: ko.Mask) -> float:
    return 1.0 - ko.metrics.jaccard(a, b)


# ---------------------------------------------------------------------------- the pipeline
def pipeline(measures: bool = True) -> ko.Machine:
    """The PDI pipeline; `measures=False` stops at the smoothed contour (other demos add their own measures)."""
    remove_hair = ko.Pipeline.linear(
        [
            ko.apply(ops.color.to_gray).on("image", into="extras.gray"),
            ko.apply(ops.morph.black_hat, size=HAIR_ELEMENT, shape=Shape.RECTANGLE).on(
                "extras.gray", into="extras.hair"
            ),
            ko.apply(ops.threshold.fixed, value=HAIR_THRESHOLD).on("extras.hair"),
            ko.apply(ops.morph.dilate, size=HAIR_DILATION, shape=Shape.RECTANGLE).on("extras.hair"),
            ko.apply(ops.inpaint.inpaint, radius=INPAINT_RADIUS, method=Method.NAVIER_STOKES).on(
                "image", "extras.hair"
            ),
        ],
        name="remove_hair",
        flag="remove_hair",
    )
    segment = ko.Pipeline.linear(
        [
            ko.apply(ops.color.channel, name=Channel.SATURATION).on("image", into="extras.channel"),
            ko.apply(ops.filters.gaussian, sigma=CHANNEL_SIGMA).on("extras.channel").with_flag("smooth_channel"),
            ko.apply(valid_pixels).on("image", into="extras.valid").with_flag("exclude_vignette"),
            # Otsu on the valid pixels (all of them when the vignette step is off); lesion = more saturated
            ko.apply(ops.threshold.otsu, above=True).on("extras.channel", "extras.valid?", into="mask"),
        ],
        name="segment",
    )
    refine = ko.Pipeline.linear(
        [
            ko.apply(ops.morph.opening, size=REFINE_ELEMENT).on("mask").with_flag("opening"),
            ko.apply(ops.morph.closing, size=REFINE_ELEMENT).on("mask").with_flag("closing"),
            ko.apply(ops.regions.fill_holes).on("mask").with_flag("fill_holes"),
            ko.apply(ops.regions.central, min_fraction=MIN_REGION_FRACTION).on("mask").with_flag("select_region"),
            ko.apply(ops.contour.find).on("mask", into="contour"),
            smooth_contour.with_flag("smooth_contour"),
            *([measure] if measures else []),
        ],
        name="refine",
    )
    return ko.Pipeline.linear([standardize, remove_hair, segment, refine], name="lesion_segmentation")


# ---------------------------------------------------------------------------- the demo
def load(images: Path, masks: Path, limit: int) -> list[ko.Sample]:
    folder = ko.PairedFolder(images, masks, suffix="_segmentation.png")
    samples = list(islice(folder, limit))
    if not samples:
        raise SystemExit(f"no image/mask pairs found in {images} and {masks}")
    return samples


def remove_one(flags: Sequence[str]) -> list[ko.Variant]:
    """The full pipeline, the pipeline without each optional step, and the pipeline without any."""
    without_each = [ko.Variant(label=f"without {flag}", flags=ko.Flags(enabled={flag: False})) for flag in flags]
    nothing = ko.Variant(label="none", flags=ko.Flags(enabled=dict.fromkeys(flags, False)))
    return [ko.experiments.baseline("full"), *without_each, nothing]


def show_one(segmentation: ko.Machine, sample: ko.Sample, output: Path) -> None:
    trace = ko.trace(segmentation, sample.frame)
    ko.viz.save(ko.viz.trail(trace, columns=5), output / f"steps_{sample.id}.png")
    ko.viz.animate(trace, output / f"steps_{sample.id}.gif", width=480)
    final = trace.tree().frame
    if final.mask is not None and final.reference is not None:
        ko.viz.save(
            ko.viz.compare(final.image, final.mask, final.reference, sample.id), output / f"compare_{sample.id}.png"
        )


def save_masks(segmentation: ko.Machine, samples: list[ko.Sample], output: Path) -> None:
    """Predicted masks as PNG and the shape measures of every image as `measures.csv`."""
    results = ko.run_batch(segmentation, samples, executor=ko.exec.Thread())
    for result in results:
        mask = result.frame.mask if result.frame.mask is not None else np.zeros(result.frame.image.shape[:2], bool)
        ko.io.write(output / "masks" / f"{result.id}.png", mask)
    ko.tables.of_results(results).to_csv(output / "measures.csv")


def report(table: ko.ResultTable, output: Path) -> None:
    table.save(output)
    summary = table.summary("dice")
    comparison = table.against("full")
    summary.join(comparison[["difference", "p_holm", "better", "worse"]]).to_csv(output / "ablation.csv")
    means = pd.DataFrame({"variant": summary.index, "dice": summary["mean"].to_numpy()})
    ko.viz.save(ko.viz.bars(means, "variant", "dice"), output / "ablation.png")
    print(summary[["mean", "median", "ci_low", "ci_high"]].round(3).to_string())
    print()
    print(comparison[["difference", "p_holm", "better", "worse"]].round(3).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description="Skin lesion segmentation (PDI project) rebuilt with kiroshi.")
    data = Path(os.environ.get("ISIC_DATA", Path(__file__).parents[1] / "data"))  # ISIC 2018 folders (demo/README.md)
    parser.add_argument("--images", type=Path, default=data / "ISIC2018_Task1-2_Validation_Input")
    parser.add_argument("--masks", type=Path, default=data / "ISIC2018_Task1_Validation_GroundTruth")
    parser.add_argument("--limit", type=int, default=12, help="number of images")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output")
    parser.add_argument("--save-masks", action="store_true", help="also write the predicted masks")
    parser.add_argument(
        "--original-size", action="store_true", help="score the masks at the images' original size, not at 1024 px"
    )
    parser.add_argument("--backend", default="numpy", help="where the pipelines run: numpy (CPU) or cupy (NVIDIA GPU)")
    parser.add_argument("--profile", action="store_true", help="time every step on each available backend first")
    args = parser.parse_args()
    with ko.context(backend=args.backend):
        run(args)


def run(args: argparse.Namespace) -> None:
    """Everything the demo does, on the backend chosen with `--backend`."""
    args.output.mkdir(parents=True, exist_ok=True)
    segmentation = pipeline()
    samples = load(args.images, args.masks, args.limit)
    (args.output / "pipeline.mmd").write_text(ko.to_mermaid(segmentation))
    ko.PipelineSpec.from_node(segmentation).save(args.output / "pipeline.yaml")
    print(f"{len(samples)} images | flags: {', '.join(ko.flags_of(segmentation))}")
    ko.check(segmentation, samples[0].frame)  # every step's inputs are written before it (also done by ko.run)
    print(ko.tables.of_dataset(samples).describe().loc[["min", "max"], ["height", "width"]].to_string())

    if args.profile:
        profile = ko.profile(segmentation, samples[0].frame)
        profile.to_csv(args.output / "profile.csv")
        print(profile.round(2).to_string())
    show_one(segmentation, samples[0], args.output)
    if args.save_masks:
        save_masks(segmentation, samples, args.output)
    resolution = "input" if args.original_size else "output"
    experiment = ko.Experiment(segmentation, remove_one(FLAGS), resolution=resolution)
    table = experiment.run(samples, executor=ko.exec.Thread(), progress=True)
    report(table, args.output)
    print(f"\noutputs in {args.output}")


if __name__ == "__main__":
    main()
