"""High-level figures. They only talk to the current `Plotter`, so they work with any backend."""
# pyright: reportUnknownMemberType=false
# (matplotlib's own stubs leave some Axes/Figure method types partially unknown)

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from kiroshi.core.frame import Frame
from kiroshi.core.trace import Trace, TraceEvent
from kiroshi.ops import draw
from kiroshi.types import Image, Mask
from kiroshi.viz.plotter import current

PANEL_INCHES = 4.0


def figure(panels: int = 1, columns: int = 3, inches: float = PANEL_INCHES) -> tuple[Figure, list[Axes]]:
    """Figure with `panels` axes laid out in rows of `columns`; unused axes are hidden."""
    columns = min(columns, panels)
    rows = -(-panels // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(columns * inches, rows * inches), squeeze=False)
    flat: list[Axes] = list(axes.ravel())
    for ax in flat[panels:]:
        ax.set_visible(False)
    return fig, flat[:panels]


def show(image: Image, title: str = "", ax: Axes | None = None) -> Figure:
    """One image (gray images use a gray color map)."""
    fig, target = _single(ax)
    current().image(target, image, title)
    return fig


def grid(images: Mapping[str, Image], columns: int = 3) -> Figure:
    """Several images side by side, titled by their keys."""
    fig, axes = figure(len(images), columns)
    for ax, (title, image) in zip(axes, images.items(), strict=True):
        current().image(ax, image, title)
    fig.tight_layout()
    return fig


def overlay(image: Image, mask: Mask, title: str = "", ax: Axes | None = None) -> Figure:
    """Mask painted over the image."""
    return show(draw.overlay(image, mask), title, ax)


def compare(image: Image, prediction: Mask, reference: Mask, title: str = "", ax: Axes | None = None) -> Figure:
    """Agreement map: green where both agree on the object, orange for extra pixels, blue for missing ones."""
    painted = draw.overlay(image, prediction & reference, draw.Palette.GREEN)
    painted = draw.overlay(painted, prediction & ~reference, draw.Palette.ORANGE)
    painted = draw.overlay(painted, ~prediction & reference, draw.Palette.BLUE)
    return show(painted, title, ax)


def render(frame: Frame, field: str = "auto") -> Image:
    """A frame as one picture: its mask over the image, its contour, or the image itself (`auto` picks the richest)."""
    image = frame.image
    if field in {"auto", "contour"} and frame.contour is not None:
        return draw.polyline(image, frame.contour)
    if field in {"auto", "mask"} and frame.mask is not None:
        return draw.overlay(image, frame.mask)
    return image


def trail(trace: Trace, field: str = "auto", columns: int = 4) -> Figure:
    """Every executed step's output (skipped steps are labelled), in execution order."""
    events = trace.leaves()
    return grid({_label(event): render(event.frame, field) for event in events}, columns)


def _label(event: TraceEvent) -> str:
    path = " / ".join(event.path[1:]) or event.path[0]
    return f"{path} (skipped)" if event.skipped else path


def _single(ax: Axes | None) -> tuple[Figure, Axes]:
    if ax is not None:
        return ax.get_figure(root=True) or plt.figure(), ax  # pyright: ignore[reportReturnType]
    fig, axes = figure(1)
    return fig, axes[0]


def lines(data: pd.DataFrame, x: str, y: str, hue: str | None = None, ax: Axes | None = None) -> Figure:
    fig, target = _single(ax)
    current().lines(target, data, x, y, hue)
    return fig


def bars(data: pd.DataFrame, x: str, y: str, hue: str | None = None, ax: Axes | None = None) -> Figure:
    fig, target = _single(ax)
    current().bars(target, data, x, y, hue)
    return fig


def histogram(data: pd.DataFrame, x: str, hue: str | None = None, bins: int = 30, ax: Axes | None = None) -> Figure:
    fig, target = _single(ax)
    current().histogram(target, data, x, hue, bins)
    return fig


def boxes(data: pd.DataFrame, x: str, y: str, ax: Axes | None = None) -> Figure:
    fig, target = _single(ax)
    current().boxes(target, data, x, y)
    return fig


def save(fig: Figure, path: str | Path, dpi: int = 150, close: bool = True) -> Path:
    """Writes the figure (folders are created) and closes it unless `close=False`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=dpi, bbox_inches="tight")
    if close:
        plt.close(fig)
    return target


def stack(images: Sequence[Image]) -> Image:
    """Images of the same height side by side."""
    return np.hstack([draw.canvas(image) for image in images])
