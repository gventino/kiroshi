"""Animations of a trace: one frame per executed step."""

from pathlib import Path

import numpy as np
from PIL import Image as PILImage

from kiroshi.core.trace import Trace
from kiroshi.ops import draw, geometry
from kiroshi.types import Image
from kiroshi.viz.views import changed_field, render

_MARGIN = 8
_TITLE_HEIGHT = 40


def frames_of(trace: Trace, field: str = "changed", width: int = 640) -> list[Image]:
    """Each executed step's output rendered at `width` pixels (see `trail` for `field`), titled with its path."""
    pictures: list[Image] = []
    for event in trace.leaves():
        if event.skipped:
            continue
        shown = changed_field(event) if field == "changed" else field
        picture = geometry.resize(draw.canvas(render(event.frame, shown)), _fit(event.frame.image, width))
        title = np.full((_TITLE_HEIGHT, picture.shape[1], 3), 255, np.uint8)
        label = " / ".join(event.path[1:]) or event.name
        title = draw.text(title, label, (_MARGIN, _TITLE_HEIGHT - 12), draw.Palette.BLACK, scale=0.7)
        pictures.append(np.vstack([title, picture]))
    return pictures


def _fit(image: Image, width: int) -> tuple[int, int]:
    height, original = image.shape[:2]
    return width, max(1, round(height * width / original))


def animate(trace: Trace, path: str | Path, field: str = "changed", seconds: float = 0.8, width: int = 640) -> Path:
    """GIF of the trace, `seconds` per step (the last step stays three times as long)."""
    pictures = [PILImage.fromarray(picture) for picture in frames_of(trace, field, width)]
    if not pictures:
        raise ValueError("the trace has no executed steps")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    durations = [round(seconds * 1000)] * (len(pictures) - 1) + [round(3 * seconds * 1000)]
    pictures[0].save(target, save_all=True, append_images=pictures[1:], duration=durations, loop=0)
    return target
