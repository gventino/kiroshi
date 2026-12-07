"""Datasets: named frames, from folders or from memory."""

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from kiroshi import io
from kiroshi.core.frame import Frame

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})


class Sample(BaseModel):
    """A frame with an identifier (usually the file stem)."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    id: str
    frame: Frame


@runtime_checkable
class Dataset(Protocol):
    """Anything iterable over samples with a known length."""

    def __iter__(self) -> Iterator[Sample]: ...

    def __len__(self) -> int: ...


class Samples:
    """In-memory dataset."""

    def __init__(self, samples: Sequence[Sample]) -> None:
        self._samples = list(samples)

    def __iter__(self) -> Iterator[Sample]:
        return iter(self._samples)

    def __len__(self) -> int:
        return len(self._samples)


class ImageFolder:
    """Every image in a folder (sorted by name), read lazily as RGB `uint8`."""

    def __init__(self, folder: str | Path, pattern: str = "*") -> None:
        self.paths = sorted(p for p in Path(folder).glob(pattern) if p.suffix.lower() in IMAGE_SUFFIXES)

    def __iter__(self) -> Iterator[Sample]:
        return (Sample(id=path.stem, frame=Frame(image=io.read(path))) for path in self.paths)

    def __len__(self) -> int:
        return len(self.paths)


class PairedFolder:
    """Images paired with reference masks by name: `ISIC_1.jpg` <-> `ISIC_1{suffix}` in `references`.

    Images without a reference are skipped; `missing` lists them.
    """

    def __init__(self, images: str | Path, references: str | Path, suffix: str = ".png") -> None:
        self.candidates = [(path, Path(references) / f"{path.stem}{suffix}") for path in ImageFolder(images).paths]
        self.pairs = [pair for pair in self.candidates if pair[1].exists()]

    @property
    def missing(self) -> list[str]:
        """Image ids without a reference mask."""
        paired = {image for image, _ in self.pairs}
        return [image.stem for image, _ in self.candidates if image not in paired]

    def __iter__(self) -> Iterator[Sample]:
        for image, reference in self.pairs:
            yield Sample(id=image.stem, frame=Frame(image=io.read(image), reference=io.read_mask(reference)))

    def __len__(self) -> int:
        return len(self.pairs)
