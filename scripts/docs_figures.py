"""Figures and diagrams for the documentation, made from a synthetic lesion: `just docs-figures`."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import kiroshi as ko
from kiroshi import ops

ASSETS = Path(__file__).parents[1] / "docs" / "assets"
SIZE = 240


def lesion() -> ko.Frame:
    """A dark, saturated ellipse with a ragged border on noisy skin."""
    rng = np.random.default_rng(7)
    y, x = np.mgrid[:SIZE, :SIZE]
    angle = np.arctan2(y - SIZE / 2, x - SIZE / 2)
    radius = 1 + 0.12 * np.sin(5 * angle) + 0.05 * np.sin(13 * angle)
    mask = ((y - SIZE / 2) / 70) ** 2 + ((x - SIZE / 2) / 90) ** 2 <= radius**2
    image = np.empty((SIZE, SIZE, 3))
    image[:] = (212, 170, 150)
    image[mask] = (112, 58, 44)
    image += rng.normal(0, 9, image.shape)
    return ko.Frame(image=np.clip(image, 0, 255).astype(np.uint8))


def main() -> None:
    segment = ko.Pipeline.linear(
        [
            ko.apply(ops.color.channel, name=ops.color.Channel.SATURATION).on("image", into="extras.s"),
            ko.apply(ops.filters.gaussian, sigma=2).on("extras.s").with_flag("smooth"),
            ko.apply(ops.threshold.otsu).on("extras.s", into="mask"),
            ko.apply(ops.regions.fill_holes).on("mask"),
            ko.apply(ops.contour.find).on("mask", into="contour"),
        ],
        name="segment",
    )
    edges = ko.Pipeline.linear(
        [
            ko.apply(ops.color.to_gray).on("image", into="extras.gray"),
            ko.Parallel(
                {
                    "loose": ko.apply(ops.edges.canny, low=20, high=60).on("extras.gray", into="extras.edges"),
                    "tight": ko.apply(ops.edges.canny, low=100, high=200).on("extras.gray", into="extras.edges"),
                },
                name="canny",
                merge=ko.merge.namespaced,
            ),
        ],
        name="edges",
    )
    ko.viz.save(ko.viz.trail(ko.trace(segment, lesion()), columns=5), ASSETS / "trail.png", dpi=110)
    (ASSETS / "segment.mmd").write_text(ko.to_mermaid(segment) + "\n")
    (ASSETS / "edges.mmd").write_text(ko.to_mermaid(edges) + "\n")
    print(f"figures in {ASSETS}")


if __name__ == "__main__":
    main()
