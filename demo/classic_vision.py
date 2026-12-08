"""A tour of classic computer vision with `ko.ops`, on synthetic images with known answers.

1. Counting touching coins: Otsu, hole filling, distance transform and watershed.
2. Image registration: ORB keypoints, descriptor matching, RANSAC homography and warping back.
3. Three edge detectors in a parallel block whose outputs share names, merged with `namespaced`.
4. Frequency filters, CLAHE, Hough lines and template matching, used as plain functions.
5. Mistakes caught early: a miswired pipeline (`ko.check`), a failing step (`StepError` says where and
   with what input) and an attempt to modify a frame's array in place (frames are read-only).

The pipelines run with `ko.context(validate_frames=True)`, which re-checks every step's output frame
(handy while developing new steps). `--images` adds the edge block on real images read with `ImageFolder`.

    uv run python demo/classic_vision.py [--images <folder>]
"""

import argparse
import os
from itertools import islice
from pathlib import Path

import numpy as np

import kiroshi as ko
from kiroshi import ops
from kiroshi.errors import StepError, WiringError

RNG = np.random.default_rng(7)
COINS = [(60, 60, 34), (115, 70, 30), (90, 120, 32), (165, 150, 28), (200, 90, 26), (45, 160, 24)]  # x, y, r
TRUE_HOMOGRAPHY = np.array([[0.92, -0.18, 30.0], [0.15, 0.95, -12.0], [1e-4, -5e-5, 1.0]])


# ---------------------------------------------------------------------------- 1. touching coins
def coins_image(size: int = 240) -> ko.Gray:
    y, x = np.ogrid[:size, :size]
    image = np.full((size, size), 60.0)
    for cx, cy, radius in COINS:
        image[(x - cx) ** 2 + (y - cy) ** 2 <= radius**2] = 200
    return np.clip(image + RNG.normal(0, 12, image.shape), 0, 255).astype(np.uint8)


PEAK_WINDOW = 45  # a coin center is the largest distance in a window just smaller than the smallest coin (48 px)
MIN_PEAK = 10  # and at least this far from the background (px)


def markers(mask: ko.Mask, distance: ko.Gray) -> np.ndarray:
    """Watershed seeds: one per coin center (local maximum of the distance), plus the sure background."""
    peaks = (distance >= ops.morph.dilate(distance, PEAK_WINDOW, ops.morph.Shape.RECTANGLE)) & (distance > MIN_PEAK)
    centers = ops.regions.components(ops.morph.dilate(peaks, 5))
    seeds = centers.labels + 1  # coins get labels 2.., the rest 1
    seeds[mask & (centers.labels == 0)] = 0  # unknown: coin pixels between the centers and the background
    return seeds.astype(np.int32)


def count_regions(labels: np.ndarray) -> int:
    return int(np.count_nonzero(np.unique(labels) > 1))


def coin_counter() -> ko.Machine:
    return ko.Pipeline.linear(
        [
            ko.apply(ops.filters.gaussian, sigma=2.0),
            ko.apply(ops.threshold.otsu).on("image", into="mask"),
            ko.apply(ops.regions.fill_holes).on("mask"),
            ko.apply(ops.transforms.distance).on("mask", into="extras.distance"),
            ko.apply(markers).on("mask", "extras.distance", into="extras.markers"),
            ko.apply(ops.transforms.watershed).on("image", "extras.markers", into="extras.labels"),
            ko.apply(count_regions).on("extras.labels", into="meta.coins"),
        ],
        name="count_coins",
    )


# ---------------------------------------------------------------------------- 2. registration
def texture(size: int = 320) -> ko.Gray:
    noise = (RNG.random((size, size)) * 255).astype(np.uint8)
    return ops.filters.gaussian(noise, 2.0)


def register(fixed: ko.Gray, moving: ko.Gray) -> tuple[np.ndarray, ko.Gray, int]:
    """Homography that maps `fixed` onto `moving`, the moving image warped back, and the inlier count."""
    a, b = ops.features.detect(fixed), ops.features.detect(moving)
    pairs = ops.features.match(a, b)
    matrix, inliers = ops.features.homography(a.points[pairs[:, 0]], b.points[pairs[:, 1]])
    restored = ops.geometry.warp_perspective(moving, np.linalg.inv(matrix), (fixed.shape[1], fixed.shape[0]))
    return matrix, restored, int(inliers.sum())


# ---------------------------------------------------------------------------- 3. edges in parallel
def edge_pixels(edges: ko.Mask) -> int:
    return int(edges.sum())


def strong(values: ko.Gray, fraction: float = 0.25) -> ko.Mask:
    """Pixels whose absolute response is above `fraction` of the strongest one."""
    return np.abs(values) > fraction * np.abs(values).max()


def edge_branch(name: str, *detector: ko.Apply) -> ko.Machine:
    """Every branch writes the same names (`extras.edges` as a mask, `meta.edge_pixels`)."""
    count = ko.apply(edge_pixels).on("extras.edges", into="meta.edge_pixels")
    return ko.Pipeline.linear([*detector, count], name=name)


def edge_detectors() -> ko.Parallel:
    """`namespaced` keeps every branch's output under its branch name: `extras.canny.edges`, ..."""
    return ko.Parallel(
        {
            "canny": edge_branch("canny", ko.apply(ops.edges.canny).on("image", into="extras.edges")),
            "sobel": edge_branch(
                "sobel",
                ko.apply(ops.edges.magnitude).on("image", into="extras.edges"),
                ko.apply(strong).on("extras.edges"),
            ),
            "laplacian": edge_branch(
                "laplacian",
                ko.apply(ops.edges.laplacian).on("image", into="extras.edges"),
                ko.apply(strong).on("extras.edges"),
            ),
        },
        name="edges",
        merge=ko.merge.namespaced,
    )


def edge_masks(frame: ko.Frame) -> dict[str, ko.Mask]:
    return {f"edges: {name}": frame.extra(f"{name}.edges") for name in ("canny", "sobel", "laplacian")}


# ---------------------------------------------------------------------------- 4. plain functions
def stripes(size: int = 128) -> ko.Gray:
    x = np.arange(size)
    slow, fast = np.sin(2 * np.pi * x / 64), 0.5 * np.sin(2 * np.pi * x / 4)
    return np.tile((slow + fast + 1.5) / 3, (size, 1))


def grid_lines(size: int = 160) -> ko.Mask:
    lines = np.zeros((size, size), bool)
    lines[40, 10:150], lines[10:150, 90] = True, True
    return lines


def tour(output: Path) -> dict[str, np.ndarray]:
    frequency = stripes()
    low, high = ops.frequency.low_pass(frequency, 0.1), ops.frequency.high_pass(frequency, 0.1)
    print(
        f"frequency: std {frequency.std():.3f}; low-pass {low.std():.3f} (slow wave), high-pass {high.std():.3f} (fast)"
    )
    dark = (coins_image() * 0.25 + 20).astype(np.uint8)
    boosted = ops.histogram.clahe(dark, clip=3.0)
    print(f"CLAHE: contrast (std) {dark.std():.1f} -> {boosted.std():.1f}")
    segments = ops.transforms.hough_lines(grid_lines(), votes=40)
    print(f"Hough: {len(segments)} segments on a grid of 2 lines")
    scene = coins_image()
    template = scene[30:90, 30:90].copy()
    x, y, score = ops.transforms.best_match(scene, template)
    print(f"template matching: found at ({x}, {y}), expected (30, 30), score {score:.2f}")
    found = ops.draw.rectangle(scene, (x, y, 60, 60), ops.draw.Palette.ORANGE, 2)
    drawn = ops.draw.canvas(grid_lines())
    for x1, y1, x2, y2 in segments:
        drawn = ops.draw.line(drawn, (x1, y1), (x2, y2), ops.draw.Palette.VERMILION, 2)
    return {"low-pass": low, "high-pass": high, "dark": dark, "CLAHE": boosted, "Hough": drawn, "template": found}


# ---------------------------------------------------------------------------- the demo
# ---------------------------------------------------------------------------- 5. mistakes caught early
def mistakes() -> None:
    gray = ko.apply(ops.color.to_gray).on("image", into="extras.gray")
    miswired = ko.Pipeline.linear(
        [ko.apply(ops.threshold.otsu).on("extras.gray", into="mask"), gray], name="miswired"
    )  # thresholds the gray image before computing it
    try:
        ko.check(miswired, ["image"])
    except WiringError as error:
        print(f"\n{error}")
    broken = ko.Pipeline.linear([gray, ko.apply(ops.geometry.resize, size=(0, 0)).on("extras.gray")], name="broken")
    try:
        ko.run(broken, ko.Frame(image=np.zeros((8, 8, 3), np.uint8)))
    except StepError as error:
        print(str(error).splitlines()[0][:100] + " ...")
        print(str(error).splitlines()[-1])
    frame = ko.Frame(image=np.zeros((8, 8), np.uint8))
    try:
        frame.image[0, 0] = 1
    except ValueError as error:
        print(f"in-place change refused: {error}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Classic computer vision with kiroshi.")
    data = Path(os.environ.get("ISIC_DATA", Path(__file__).parents[1] / "data"))  # optional real images
    parser.add_argument("--images", type=Path, default=data / "ISIC2018_Task1-2_Validation_Input")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output" / "vision")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    panels: dict[str, np.ndarray] = {}

    with ko.context(validate_frames=True):
        coins = ko.run(coin_counter(), ko.Frame(image=coins_image()))
        edges = ko.run(edge_detectors(), ko.Frame(image=coins_image()), executor=ko.exec.Thread())
    print(f"coins: counted {coins.meta['coins']}, expected {len(COINS)}")
    panels["coins"] = ops.draw.overlay(
        coins.image, ops.morph.gradient(coins.extra("labels") > 1, 3), ops.draw.Palette.YELLOW, 1.0
    )
    panels["watershed"] = ops.draw.canvas((coins.extra("labels").clip(0) * 30 % 255).astype(np.uint8))
    print("edge pixels per detector (namespaced merge):", dict(edges.meta))
    panels |= edge_masks(edges)

    fixed = texture()
    moving = ops.geometry.warp_perspective(fixed, TRUE_HOMOGRAPHY)
    matrix, restored, inliers = register(fixed, moving)
    error = np.abs(matrix / matrix[2, 2] - TRUE_HOMOGRAPHY)[:2, :2].max()
    print(f"registration: {inliers} inliers, largest error in the linear part {error:.4f}")
    panels |= {"fixed": fixed, "moving": moving, "registered": restored}
    panels |= tour(args.output)

    if args.images.exists():
        for sample in islice(ko.ImageFolder(args.images), 2):
            small = ops.color.to_gray(ops.geometry.standardize(sample.frame.image, 512))
            real = ko.run(edge_detectors(), ko.Frame(image=small), executor=ko.exec.Thread())
            panels[f"{sample.id}: canny"] = real.extra("canny.edges")
    ko.viz.save(ko.viz.grid(panels, columns=4), args.output / "tour.png")
    mistakes()
    print(f"\noutputs in {args.output}")


if __name__ == "__main__":
    main()
