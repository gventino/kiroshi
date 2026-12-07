"""Tracking an object in a video, frame by frame, with processes and a disk cache.

A synthetic video of a bright disk moving along a known path is written with `ko.io.write_video`, read
back with `ko.io.read_video`, and every frame goes through the same pipeline with `ko.run_batch` in worker
processes. A `DiskCache` keeps every step's output, so running the demo again reads them back instead of
recomputing. The position is estimated twice in a parallel block (contour centroid and region moments);
both branches write `meta.position`, and the `last_wins` merge keeps the last branch's estimate.

    uv run python demo/video_tracking.py

Outputs (in --output): the input and annotated videos, the trajectory (`trajectory.csv`) and its figure.
"""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

import kiroshi as ko
from kiroshi import ops

WIDTH, HEIGHT, FRAMES, RADIUS = 192, 144, 90, 14
FPS = 15


def true_path(index: int) -> tuple[float, float]:
    """A Lissajous curve inside the frame."""
    t = 2 * np.pi * index / FRAMES
    return WIDTH / 2 + 0.35 * WIDTH * np.sin(t), HEIGHT / 2 + 0.3 * HEIGHT * np.sin(2 * t)


def synthetic_frames(seed: int = 3) -> list[ko.Image]:
    rng = np.random.default_rng(seed)
    y, x = np.ogrid[:HEIGHT, :WIDTH]
    frames: list[ko.Image] = []
    for index in range(FRAMES):
        cx, cy = true_path(index)
        image = np.full((HEIGHT, WIDTH, 3), (40, 60, 80), np.float64)
        image[(x - cx) ** 2 + (y - cy) ** 2 <= RADIUS**2] = (240, 200, 60)
        frames.append(np.clip(image + rng.normal(0, 18, image.shape), 0, 255).astype(np.uint8))
    return frames


# ---------------------------------------------------------------------------- the pipeline
def moments_centroid(mask: ko.Mask) -> tuple[float, float]:
    return ops.regions.moments(mask).centroid


def tracker() -> ko.Machine:
    position = ko.Parallel(
        {
            "contour": ko.Pipeline.linear(
                [
                    ko.apply(ops.contour.find).on("mask", into="contour"),
                    ko.apply(ops.contour.centroid).on("contour", into="meta.position"),
                ],
                name="contour",
            ),
            "moments": ko.apply(moments_centroid).on("mask", into="meta.position"),
        },
        name="position",
        merge=ko.merge.last_wins,  # both write meta.position; the branch listed last (moments) wins
    )
    return ko.Pipeline.linear(
        [
            ko.apply(ops.color.to_gray).on("image", into="extras.gray"),
            ko.apply(ops.filters.gaussian, sigma=2.0).on("extras.gray"),
            ko.apply(ops.threshold.otsu).on("extras.gray", into="mask"),
            ko.apply(ops.regions.largest).on("mask"),
            position,
        ],
        name="tracker",
    )


# ---------------------------------------------------------------------------- the demo
def track(
    samples: list[ko.Sample], cache: ko.DiskCache, workers: int, progress: bool = False
) -> tuple[list[ko.Sample], float]:
    start = perf_counter()
    executor = ko.exec.Process(workers=workers)
    results = ko.run_batch(tracker(), samples, executor=executor, cache=cache, progress=progress)
    return results, perf_counter() - start


def slowest_steps(samples: list[ko.Sample], workers: int) -> None:
    """Traces recorded in the worker processes, summarised per step."""
    traces = ko.trace_batch(tracker(), samples, executor=ko.exec.Process(workers=workers))
    times = ko.tables.step_times(traces)
    print("slowest steps:\n" + times.head(3).round({"total": 3, "mean": 5, "share": 2}).to_string())


def annotate(results: list[ko.Sample]) -> list[ko.Image]:
    """Each frame with the estimated position, the path so far and the frame number."""
    path = np.array([result.frame.meta["position"] for result in results])
    frames: list[ko.Image] = []
    for index, result in enumerate(results):
        image = ops.draw.polyline(result.frame.image, path[: index + 1], ops.draw.Palette.SKY_BLUE, 1, closed=False)
        image = ops.draw.circle(image, tuple(path[index]), RADIUS, ops.draw.Palette.VERMILION, 2)
        frames.append(ops.draw.text(image, f"{index:02d}", (6, 18), ops.draw.Palette.WHITE, scale=0.5))
    return frames


def trajectory(results: list[ko.Sample]) -> pd.DataFrame:
    rows: list[dict[str, float]] = []
    for index, result in enumerate(results):
        (x, y), (tx, ty) = result.frame.meta["position"], true_path(index)
        rows.append(
            {"frame": index, "x": x, "y": y, "true_x": tx, "true_y": ty, "error": float(np.hypot(x - tx, y - ty))}
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Video tracking with kiroshi.")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output" / "video")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    video = ko.io.write_video(args.output / "input.mp4", synthetic_frames(), fps=FPS)
    frames = list(ko.io.read_video(video))
    samples = [ko.Sample(id=f"frame_{index:03d}", frame=ko.Frame(image=image)) for index, image in enumerate(frames)]
    print(f"read {len(frames)} frames of {frames[0].shape[1]}x{frames[0].shape[0]} from {video.name}")

    cache = ko.DiskCache(args.output / "cache", max_bytes=200 * 2**20)
    cache.clear()  # start cold, so the first run computes everything
    results, first = track(samples, cache, args.workers, progress=True)
    _, second = track(samples, cache, args.workers)
    stats = cache.stats()
    print(f"first run {first:.2f} s, second run {second:.2f} s (read from {stats['entries']} cached outputs,")
    print(f"{stats['bytes'] / 2**20:.1f} MB on disk)")
    slowest_steps(samples, args.workers)

    table = trajectory(results)
    table.to_csv(args.output / "trajectory.csv", index=False)
    print(f"position error: mean {table['error'].mean():.2f} px, max {table['error'].max():.2f} px")
    ko.io.write_video(args.output / "tracked.mp4", annotate(results), fps=FPS)
    long = table.melt(id_vars="frame", value_vars=["x", "true_x", "y", "true_y"], var_name="coordinate")
    ko.viz.save(ko.viz.lines(long, "frame", "value", hue="coordinate"), args.output / "trajectory.png")
    print(f"outputs in {args.output}")


if __name__ == "__main__":
    main()
