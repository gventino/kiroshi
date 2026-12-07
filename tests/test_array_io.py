from pathlib import Path

import numpy as np
import pytest

import kiroshi as ko
from kiroshi import array, io


def test_float_and_uint8_round_trip() -> None:
    pixels = np.array([[0, 128, 255]], np.uint8)
    as_float = array.to_float(pixels)
    assert as_float.dtype == np.float32 and as_float.max() == 1.0
    assert np.array_equal(array.to_uint8(as_float), pixels)


def test_to_uint8_handles_masks_and_clips_floats() -> None:
    assert array.to_uint8(np.array([True, False])).tolist() == [255, 0]
    assert array.to_uint8(np.array([-0.5, 2.0])).tolist() == [0, 255]


def test_to_mask_normalize_and_gray_to_rgb() -> None:
    assert array.to_mask(np.array([0, 3])).tolist() == [False, True]
    assert array.normalize(np.array([2, 4, 6])).tolist() == [0.0, 0.5, 1.0]
    assert array.normalize(np.full(3, 7)).tolist() == [0.0, 0.0, 0.0]
    assert array.gray_to_rgb(np.zeros((2, 3))).shape == (2, 3, 3)


def test_read_write_keeps_rgb_order(tmp_path: Path) -> None:
    image = np.zeros((4, 5, 3), np.uint8)
    image[..., 0] = 200  # red
    path = io.write(tmp_path / "sub" / "red.png", image)
    assert np.array_equal(io.read(path), image)
    assert io.read(path, io.Mode.GRAY).shape == (4, 5)


def test_masks_are_written_as_0_255_and_read_back_as_bool(tmp_path: Path) -> None:
    mask = np.eye(4, dtype=bool)
    path = io.write(tmp_path / "mask.png", mask)
    assert io.read(path, io.Mode.GRAY).max() == 255
    assert np.array_equal(io.read_mask(path), mask)


def test_read_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        io.read(tmp_path / "nope.png")


def test_video_round_trip(tmp_path: Path) -> None:
    frames = [np.full((16, 16, 3), value, np.uint8) for value in (0, 128, 255)]
    path = io.write_video(tmp_path / "clip.avi", frames, fps=5, codec="MJPG")
    read_back = list(io.read_video(path))
    assert len(read_back) == 3 and read_back[0].shape == (16, 16, 3)
    assert abs(int(read_back[1].mean()) - 128) < 8


def test_image_and_paired_folders(tmp_path: Path) -> None:
    for name in ("b", "a", "c"):
        io.write(tmp_path / "images" / f"{name}.jpg", np.zeros((4, 4, 3), np.uint8))
    for name in ("a", "b"):
        io.write(tmp_path / "masks" / f"{name}_seg.png", np.ones((4, 4), bool))
    (tmp_path / "images" / "notes.txt").write_text("ignored")

    folder = ko.ImageFolder(tmp_path / "images")
    assert len(folder) == 3 and [sample.id for sample in folder] == ["a", "b", "c"]

    paired = ko.PairedFolder(tmp_path / "images", tmp_path / "masks", suffix="_seg.png")
    samples = list(paired)
    assert len(paired) == 2 and paired.missing == ["c"]
    assert samples[0].frame.reference is not None and samples[0].frame.reference.all()


def test_in_memory_dataset() -> None:
    samples = ko.Samples([ko.Sample(id="x", frame=ko.Frame(image=np.zeros((2, 2))))])
    assert isinstance(samples, ko.Dataset) and len(samples) == 1 and next(iter(samples)).id == "x"
