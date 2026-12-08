"""The Python examples in the documentation run as written, page by page, on synthetic lesion images.

Each page runs as one script in a process of its own, so what an example registers or sets globally (steps,
guards, the plotting backend) does not leak into the other tests.
"""

import re
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

import kiroshi as ko
from kiroshi.types import Image, Mask

DOCS = Path(__file__).parents[1] / "docs"
BLOCK = re.compile(r"^( *)```python[^\n]*\n(.*?)^\1```", re.DOTALL | re.MULTILINE)
INCLUDE = "--8<--"  # a block that only includes a file (the demos' sources) is not an example
PRELUDE = 'import matplotlib\nmatplotlib.use("Agg")\n'
SIZE = 160


def examples(page: Path) -> list[str]:
    blocks = (textwrap.dedent(code) for _, code in BLOCK.findall(page.read_text()))
    return [code for code in blocks if not code.lstrip().startswith(INCLUDE)]


PAGES = [page for page in sorted(DOCS.rglob("*.md")) if examples(page)]


def lesion(seed: int) -> tuple[Image, Mask]:
    """A dark, saturated ellipse on noisy skin, and its mask."""
    rng = np.random.default_rng(seed)
    y, x = np.ogrid[:SIZE, :SIZE]
    cy, cx = SIZE // 2 + rng.integers(-15, 15), SIZE // 2 + rng.integers(-15, 15)
    ry, rx = rng.integers(25, 45), rng.integers(25, 45)
    mask = ((y - cy) / ry) ** 2 + ((x - cx) / rx) ** 2 <= 1
    image = np.empty((SIZE, SIZE, 3), np.float64)
    image[:] = (205, 165, 145)
    image[mask] = (110, 55, 40)
    image += rng.normal(0, 6, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8), mask


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """`lesion.jpg`, and `images/` with `masks/` (`*_segmentation.png`)."""
    (tmp_path / "images").mkdir()
    (tmp_path / "masks").mkdir()
    for index in range(4):
        image, mask = lesion(index)
        ko.io.write(tmp_path / "images" / f"ISIC_{index:04d}.jpg", image)
        ko.io.write(tmp_path / "masks" / f"ISIC_{index:04d}_segmentation.png", mask.astype(np.uint8) * 255)
    ko.io.write(tmp_path / "lesion.jpg", lesion(42)[0])
    return tmp_path


@pytest.mark.parametrize("page", PAGES, ids=[str(page.relative_to(DOCS)) for page in PAGES])
def test_examples_run(page: Path, workspace: Path) -> None:
    script = workspace / "example.py"
    script.write_text(PRELUDE + "\n".join(examples(page)))
    run = subprocess.run([sys.executable, script], cwd=workspace, capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"{page.relative_to(DOCS)}:\n{run.stderr}"
