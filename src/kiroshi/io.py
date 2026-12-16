"""Reading and writing images and video. The only place where OpenCV's BGR and 0/255 conventions are converted."""

from collections.abc import Iterable, Iterator
from enum import StrEnum
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from kiroshi.array import is_color, to_mask, to_uint8
from kiroshi.backend import to_host
from kiroshi.types import Image, Mask

_RGBA_CHANNELS = 4


class Mode(StrEnum):
    COLOR = "color"
    GRAY = "gray"
    UNCHANGED = "unchanged"


_READ_FLAGS = {Mode.COLOR: cv2.IMREAD_COLOR, Mode.GRAY: cv2.IMREAD_GRAYSCALE, Mode.UNCHANGED: cv2.IMREAD_UNCHANGED}


def read(path: str | Path, mode: Mode = Mode.COLOR) -> Image:
    """RGB (or gray) `uint8` image. Raises `FileNotFoundError` instead of returning `None` like OpenCV."""
    image = cv2.imread(str(path), _READ_FLAGS[mode])
    if image is None:
        raise FileNotFoundError(f"cannot read image {path}")
    return from_bgr(np.asarray(image))


def read_mask(path: str | Path, threshold: int = 0) -> Mask:
    """Boolean mask from a grayscale image (pixels above `threshold`)."""
    return to_mask(read(path, Mode.GRAY), threshold)


def write(path: str | Path, image: NDArray[Any]) -> Path:
    """Writes RGB, gray, float or boolean arrays (converted to 8 bits, copied to the host if they live on a GPU);
    creates the folder if needed."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(target), to_bgr(to_uint8(to_host(image)))):
        raise OSError(f"cannot write image {target}")
    return target


def from_bgr(image: NDArray[Any]) -> Image:
    """OpenCV's BGR(A) order to RGB(A); single-channel images are returned unchanged."""
    if not is_color(image):
        return image
    code = cv2.COLOR_BGRA2RGBA if image.shape[2] == _RGBA_CHANNELS else cv2.COLOR_BGR2RGB
    return np.asarray(cv2.cvtColor(image, code))


def to_bgr(image: NDArray[Any]) -> NDArray[Any]:
    """RGB(A) to OpenCV's BGR(A) order; single-channel images are returned unchanged."""
    if not is_color(image):
        return image
    code = cv2.COLOR_RGBA2BGRA if image.shape[2] == _RGBA_CHANNELS else cv2.COLOR_RGB2BGR
    return np.asarray(cv2.cvtColor(image, code))


def read_video(path: str | Path) -> Iterator[Image]:
    """RGB frames of a video, one at a time."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    try:
        yield from _frames(capture)
    finally:
        capture.release()


def _frames(capture: cv2.VideoCapture) -> Iterator[Image]:
    while True:
        ok, frame = capture.read()
        if not ok:
            return
        yield from_bgr(np.asarray(frame))


def write_video(path: str | Path, frames: Iterable[NDArray[Any]], fps: float = 30, codec: str = "mp4v") -> Path:
    """Writes RGB frames (all the same size) to a video file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    writer: cv2.VideoWriter | None = None
    try:
        for frame in frames:
            pixels = to_bgr(to_uint8(to_host(frame)))
            writer = writer or _open_writer(target, pixels, fps, codec)
            writer.write(pixels)
    finally:
        if writer is not None:
            writer.release()
    return target


def _open_writer(target: Path, first: NDArray[Any], fps: float, codec: str) -> cv2.VideoWriter:
    height, width = first.shape[:2]
    fourcc = cv2.VideoWriter.fourcc(*codec)
    return cv2.VideoWriter(str(target), fourcc, fps, (width, height), isColor=is_color(first))
