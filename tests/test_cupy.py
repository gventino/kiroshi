"""The CuPy backend against OpenCV: every GPU implementation gives OpenCV's result (exactly, or within one
level for `uint8` filters, where OpenCV uses fixed-point arithmetic). Needs CuPy and an NVIDIA GPU."""

import warnings
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from numpy.typing import NDArray

import kiroshi as ko
from kiroshi import ops
from kiroshi.errors import HostFallbackWarning
from kiroshi.ops.color import Channel
from kiroshi.ops.morph import Operation, Shape
from shapes import disk, rgb_with_disk

pytestmark = pytest.mark.gpu

if ko.backend.CUPY not in ko.backend.available():
    pytest.skip("needs CuPy and an NVIDIA GPU (just test-gpu)", allow_module_level=True)

CUPY = ko.backend.CUPY
EXACT, ONE_LEVEL, FLOAT = 0.0, 1.0, 1e-5


@pytest.fixture(autouse=True)
def no_fallbacks() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.simplefilter("error", HostFallbackWarning)
        yield


def textured(seed: int = 0, size: tuple[int, int] = (96, 128)) -> NDArray[np.uint8]:
    rng = np.random.default_rng(seed)
    base = np.zeros((*size, 3), np.float64)
    base[:] = (220, 170, 150)
    y, x = np.ogrid[: size[0], : size[1]]
    lesion = ((y - size[0] / 2) / 30) ** 2 + ((x - size[1] / 2) / 40) ** 2 <= 1
    base[lesion] = (120, 60, 45)
    return np.clip(base + rng.normal(0, 12, base.shape), 0, 255).astype(np.uint8)


def gray() -> NDArray[np.uint8]:
    return ops.color.channel(textured(), Channel.SATURATION)


def gray_float() -> NDArray[np.float32]:
    return (gray() / np.float32(255)).astype(np.float32)


def noisy_mask() -> NDArray[np.bool_]:
    rng = np.random.default_rng(3)
    return ops.threshold.otsu(gray()) ^ (rng.random(gray().shape) < 0.03)


def on_gpu(value: Any) -> Any:
    return ko.backend.move(value, CUPY)


def assert_same(expected: Any, found: Any, tolerance: float) -> None:
    assert ko.backend.name_of(found) == CUPY
    host = ko.backend.to_host(found)
    assert host.dtype == expected.dtype and host.shape == expected.shape
    difference = np.abs(host.astype(np.float64) - expected.astype(np.float64))
    assert difference.max(initial=0) <= tolerance


type Case = tuple[str, Callable[..., Any], Callable[[], Any], tuple[Any, ...], float]

CASES: list[Case] = [
    *[("channel", ops.color.channel, textured, (name,), EXACT) for name in Channel if name in "red green blue value"],
    ("saturation", ops.color.channel, textured, (Channel.SATURATION,), EXACT),
    ("to_gray", ops.color.to_gray, textured, (), EXACT),
    ("to_gray float", ops.color.to_gray, lambda: textured().astype(np.float32) / 255, (), FLOAT),
    ("gaussian", ops.filters.gaussian, gray, (2.0,), ONE_LEVEL),
    ("gaussian wide", ops.filters.gaussian, gray, (8.0,), ONE_LEVEL),
    ("gaussian sized", ops.filters.gaussian, gray, (1.5, 9), ONE_LEVEL),
    ("gaussian rgb", ops.filters.gaussian, textured, (3.0,), ONE_LEVEL),
    ("gaussian float", ops.filters.gaussian, gray_float, (3.0,), FLOAT),
    ("box", ops.filters.box, gray, (5,), EXACT),
    ("box even float", ops.filters.box, gray_float, (4,), FLOAT),
    ("sharpen", ops.filters.sharpen, gray, (), ONE_LEVEL),
    ("otsu", ops.threshold.otsu, gray, (), EXACT),
    ("otsu float", ops.threshold.otsu, gray_float, (), EXACT),
    ("otsu valid", ops.threshold.otsu, gray, (np.pad(disk(96, 40), ((0, 0), (16, 16))),), EXACT),
    ("fill_holes", ops.regions.fill_holes, noisy_mask, (), EXACT),
    ("largest", ops.regions.largest, noisy_mask, (), EXACT),
    ("remove_small", ops.regions.remove_small, noisy_mask, (20,), EXACT),
    ("central", ops.regions.central, noisy_mask, (), EXACT),
    ("touching_border", ops.regions.touching_border, noisy_mask, (), EXACT),
    ("sobel", ops.edges.sobel, gray_float, (1, 0), FLOAT),
    ("sobel uint8 dy", ops.edges.sobel, gray, (0, 1), EXACT),
    ("scharr", ops.edges.scharr, gray_float, (0, 1), FLOAT),
    ("magnitude", ops.edges.magnitude, gray, (), 1e-3),
    ("low_pass", ops.frequency.low_pass, gray_float, (0.2,), FLOAT),
    ("high_pass", ops.frequency.high_pass, gray_float, (0.2,), FLOAT),
    ("spectrum magnitude", ops.frequency.magnitude, gray_float, (), 1e-3),
    ("flip", ops.geometry.flip, textured, (True, True), EXACT),
    ("crop", ops.geometry.crop, textured, ((10, 5, 40, 30),), EXACT),
    ("to_float", ko.array.to_float, textured, (), FLOAT),
    ("normalize", ko.array.normalize, gray, (), FLOAT),
    ("canvas", ops.draw.canvas, gray_float, (), EXACT),
]


@pytest.mark.parametrize(("name", "operation", "make", "arguments", "tolerance"), CASES, ids=[c[0] for c in CASES])
def test_gpu_operations_give_opencvs_result(
    name: str, operation: Callable[..., Any], make: Callable[[], Any], arguments: tuple[Any, ...], tolerance: float
) -> None:
    del name
    source = make()
    assert_same(operation(source, *arguments), operation(on_gpu(source), *on_gpu(arguments)), tolerance)


@pytest.mark.parametrize("operation", list(Operation))
@pytest.mark.parametrize("shape", list(Shape))
def test_gpu_morphology_is_exact_on_masks_and_gray(operation: Operation, shape: Shape) -> None:
    for source in (noisy_mask(), gray(), gray_float()):
        expected = ops.morph.morphology(source, operation, 5, shape, 2 if operation in "erode dilate" else 1)
        found = ops.morph.morphology(on_gpu(source), operation, 5, shape, 2 if operation in "erode dilate" else 1)
        assert_same(expected, found, EXACT)


@settings(max_examples=60, deadline=None)
@given(arrays(np.bool_, st.tuples(st.integers(1, 40), st.integers(1, 40))), st.sampled_from([4, 8]))
def test_gpu_components_have_opencvs_labels_and_statistics(mask: NDArray[np.bool_], connectivity: int) -> None:
    expected, found = ops.regions.components(mask, connectivity), ops.regions.components(on_gpu(mask), connectivity)
    host = ko.backend.to_host(found)
    assert np.array_equal(host.labels, expected.labels) and np.array_equal(host.areas, expected.areas)
    assert np.array_equal(host.boxes, expected.boxes) and np.allclose(host.centroids, expected.centroids)


@settings(max_examples=60, deadline=None)
@given(arrays(np.bool_, st.tuples(st.integers(1, 40), st.integers(1, 40))))
def test_gpu_fill_holes_and_opening_are_exact(mask: NDArray[np.bool_]) -> None:
    assert_same(ops.regions.fill_holes(mask), ops.regions.fill_holes(on_gpu(mask)), EXACT)
    assert_same(ops.morph.opening(mask, 3), ops.morph.opening(on_gpu(mask), 3), EXACT)


def test_operations_without_a_gpu_version_fall_back_with_the_same_result() -> None:
    with pytest.warns(HostFallbackWarning, match="median"):
        found = ops.filters.median(on_gpu(gray()), 5)
    assert_same(ops.filters.median(gray(), 5), found, EXACT)
    with pytest.warns(HostFallbackWarning, match="gaussian"):
        assert_same(ops.filters.gaussian(gray(), 0, 5), ops.filters.gaussian(on_gpu(gray()), 0, 5), EXACT)
    with pytest.warns(HostFallbackWarning, match="morphology"):
        assert_same(ops.morph.opening(noisy_mask(), 4), ops.morph.opening(on_gpu(noisy_mask()), 4), EXACT)


def segment() -> ko.Machine:
    return ko.Pipeline.linear(
        [
            ko.apply(ops.color.channel, name=Channel.SATURATION).on("image", into="extras.s"),
            ko.apply(ops.filters.gaussian, sigma=4).on("extras.s"),
            ko.apply(ops.threshold.otsu).on("extras.s", into="mask"),
            ko.apply(ops.morph.opening, size=5).on("mask"),
            ko.apply(ops.regions.fill_holes).on("mask"),
            ko.apply(ops.regions.largest).on("mask"),
        ],
        name="segment",
    )


def test_a_whole_pipeline_runs_on_the_gpu_and_matches_the_cpu() -> None:
    frame = ko.Frame(image=textured(5, (240, 320)))
    expected, result = ko.run(segment(), frame), ko.run(segment(), frame, backend=CUPY)
    assert result.backend == ko.backend.NUMPY and result.mask is not None and expected.mask is not None
    assert np.mean(result.mask != expected.mask) < 1e-3
    recorded = ko.trace(segment(), frame, backend=CUPY)
    assert not recorded.transfers()
    assert all(ko.backend.name_of(array) == CUPY for event in recorded.leaves() for array in event.frame.arrays())


def test_device_frames_cannot_be_frozen_but_come_back_frozen() -> None:
    frame = ko.Frame(image=rgb_with_disk()).to(CUPY)
    assert frame.backend == CUPY and "on cupy" in frame.describe()
    assert not frame.to(ko.backend.NUMPY).image.flags.writeable
