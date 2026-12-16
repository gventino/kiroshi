"""High-level figures. They only talk to the current `Plotter`, so they work with any plotting backend.

Arrays and frames on a GPU (`ko.backend`) are copied to the host before they are drawn.
"""
# pyright: reportUnknownMemberType=false
# (matplotlib's own stubs leave some Axes/Figure method types partially unknown)

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from kiroshi.backend import NUMPY, to_host
from kiroshi.core.frame import Frame
from kiroshi.core.merge import changes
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
    current().image(target, to_host(image), title)
    return fig


def grid(images: Mapping[str, Image], columns: int = 3) -> Figure:
    """Several images side by side, titled by their keys."""
    fig, axes = figure(len(images), columns)
    for ax, (title, image) in zip(axes, images.items(), strict=True):
        current().image(ax, to_host(image), title)
    fig.tight_layout()
    return fig


def overlay(image: Image, mask: Mask, title: str = "", ax: Axes | None = None) -> Figure:
    """Mask painted over the image."""
    return show(draw.overlay(to_host(image), to_host(mask)), title, ax)


def compare(image: Image, prediction: Mask, reference: Mask, title: str = "", ax: Axes | None = None) -> Figure:
    """Agreement map: green where both agree on the object, orange for extra pixels, blue for missing ones."""
    image, prediction, reference = to_host((image, prediction, reference))
    painted = draw.overlay(image, prediction & reference, draw.Palette.GREEN)
    painted = draw.overlay(painted, prediction & ~reference, draw.Palette.ORANGE)
    painted = draw.overlay(painted, ~prediction & reference, draw.Palette.BLUE)
    return show(painted, title, ax)


def render(frame: Frame, field: str = "auto") -> Image:
    """A frame as one picture. `field` is `image`, `mask`, `contour`, `extras.<name>` (shown in gray)
    or `auto`: the contour if there is one, else the mask over the image, else the image."""
    frame = frame.to(NUMPY)
    if field.startswith("extras."):
        return frame.extra(field.removeprefix("extras."))
    pictures = (_RENDERERS[name](frame) for name in _PREFERENCE.get(field, ()))
    return next((picture for picture in pictures if picture is not None), frame.image)


def _contour_picture(frame: Frame) -> Image | None:
    return None if frame.contour is None else draw.polyline(frame.image, frame.contour)


def _mask_picture(frame: Frame) -> Image | None:
    return None if frame.mask is None else draw.overlay(frame.image, frame.mask)


_RENDERERS = {"contour": _contour_picture, "mask": _mask_picture}
_PREFERENCE = {"auto": ("contour", "mask"), "contour": ("contour",), "mask": ("mask",)}


def changed_field(event: TraceEvent) -> str:
    """The field a step wrote, to show what it did: contour, mask, image, or its last new or replaced extra."""
    written = changes(event.input, event.frame)
    fixed = [name for name in ("contour", "mask", "image") if name in written]
    extras = [key for key in written if key.startswith("extras.")]
    return [*fixed, *extras[-1:], "auto"][0]


def trail(trace: Trace, field: str = "changed", columns: int = 4) -> Figure:
    """Each step is shown by `field`, or with `field="changed"` (the default) by the field it wrote."""
    events = trace.leaves()
    shown = {_label(event): render(event.frame, _field(event, field)) for event in events}
    return grid(shown, columns)


def _field(event: TraceEvent, field: str) -> str:
    return changed_field(event) if field == "changed" else field


def _label(event: TraceEvent) -> str:
    path = " / ".join(event.path[1:]) or event.path[0]
    return f"{path} (skipped)" if event.skipped else path


def _single(ax: Axes | None) -> tuple[Figure, Axes]:
    if ax is not None:
        return ax.get_figure(root=True) or plt.figure(), ax  # pyright: ignore[reportReturnType]
    fig, axes = figure(1)
    return fig, axes[0]


def lines(
    data: pd.DataFrame, x: str, y: str, hue: str | None = None, ax: Axes | None = None, title: str = ""
) -> Figure:
    fig, target = _single(ax)
    current().lines(target, data, x, y, hue)
    return _titled(fig, target, title)


def bars(data: pd.DataFrame, x: str, y: str, hue: str | None = None, ax: Axes | None = None, title: str = "") -> Figure:
    fig, target = _single(ax)
    current().bars(target, data, x, y, hue)
    return _titled(fig, target, title)


def histogram(
    data: pd.DataFrame, x: str, hue: str | None = None, bins: int = 30, ax: Axes | None = None, title: str = ""
) -> Figure:
    fig, target = _single(ax)
    current().histogram(target, data, x, hue, bins)
    return _titled(fig, target, title)


def boxes(data: pd.DataFrame, x: str, y: str, ax: Axes | None = None, title: str = "") -> Figure:
    fig, target = _single(ax)
    current().boxes(target, data, x, y)
    return _titled(fig, target, title)


def heatmap(
    data: pd.DataFrame, x: str, y: str, value: str, fmt: str = ".3f", ax: Axes | None = None, title: str = ""
) -> Figure:
    """Mean `value` for each (`x`, `y`) pair of a long-format table, e.g. a two-parameter grid's scores."""
    fig, target = _single(ax)
    current().heatmap(target, data, x, y, value, fmt)
    return _titled(fig, target, title)


def _titled(fig: Figure, ax: Axes, title: str) -> Figure:
    if title:
        ax.set_title(title)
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
