import numpy as np
import pytest

from kiroshi import ops
from kiroshi.ops.color import Channel, Space
from shapes import disk, rgb_with_disk


def test_color_conversions_and_channels() -> None:
    image = rgb_with_disk()
    assert ops.color.to_gray(image).shape == (64, 64)
    assert ops.color.to_gray(ops.color.to_gray(image)).shape == (64, 64)
    hsv = ops.color.convert(image, Space.HSV)
    assert np.abs(ops.color.to_rgb(hsv, Space.HSV).astype(int) - image).max() <= 2
    red, saturation = ops.color.channel(image, Channel.RED), ops.color.channel(image, Channel.SATURATION)
    assert red[32, 32] == 120 and saturation[32, 32] > saturation[0, 0]
    assert ops.color.convert(image, Space.RGB) is image


def test_filters_keep_shape_and_smooth() -> None:
    noisy = np.random.default_rng(0).integers(0, 256, (32, 32), dtype=np.uint8)
    for result in (
        ops.filters.gaussian(noisy, 2),
        ops.filters.median(noisy, 5),
        ops.filters.box(noisy, 5),
        ops.filters.bilateral(noisy),
    ):
        assert result.shape == noisy.shape and result.std() < noisy.std()
    assert ops.filters.median(noisy.astype(np.float32) / 255, 9).dtype == np.float32
    flat = np.clip(128 + np.random.default_rng(1).normal(0, 10, (32, 32)), 0, 255).astype(np.uint8)
    assert ops.filters.denoise(flat, 15).std() < flat.std()
    assert ops.filters.sharpen(ops.filters.gaussian(noisy, 1)).std() > ops.filters.gaussian(noisy, 1).std()


def test_morphology_on_masks_and_gray() -> None:
    noisy = disk() | (np.arange(64 * 64).reshape(64, 64) % 97 == 0)  # disk plus isolated dots
    opened = ops.morph.opening(noisy, 3)
    assert opened.dtype == np.bool_ and opened.sum() < noisy.sum() and opened[32, 32]
    holed = disk().copy()
    holed[30:33, 30:33] = False
    assert ops.morph.closing(holed, 5)[31, 31]
    assert ops.morph.erode(disk(), 5).sum() < disk().sum() < ops.morph.dilate(disk(), 5).sum()
    assert ops.morph.gradient(disk(), 3).sum() < disk().sum()
    assert ops.morph.opening(noisy, 0) is noisy
    gray = np.full((32, 32), 200, np.uint8)
    gray[16, 4:28] = 40  # thin dark line
    assert ops.morph.black_hat(gray, 7)[16, 16] > 100 and ops.morph.top_hat(gray, 7).max() == 0
    assert ops.morph.kernel(5, ops.morph.Shape.CROSS).sum() == 9


def test_thresholds() -> None:
    gray = ops.color.to_gray(rgb_with_disk())
    lesion = ops.threshold.otsu(gray, above=False)
    assert lesion.sum() == disk().sum()
    assert 40 < ops.threshold.otsu_value(gray) < 220
    valid = np.zeros_like(lesion)
    valid[:, :32] = True
    assert not ops.threshold.otsu(gray, valid=valid, above=False)[:, 32:].any()
    assert ops.threshold.fixed(gray, 100, above=False).sum() == disk().sum()
    assert ops.threshold.adaptive(gray).shape == gray.shape
    grown = ops.threshold.region_grow(gray, (32, 32), tolerance=5)
    assert grown.sum() == disk().sum()


def test_edges() -> None:
    gray = ops.color.to_gray(rgb_with_disk())
    edges = ops.edges.canny(gray)
    assert edges.dtype == np.bool_ and edges.any() and not edges[32, 32]
    for result in (ops.edges.sobel(gray), ops.edges.scharr(gray), ops.edges.laplacian(gray), ops.edges.magnitude(gray)):
        assert result.dtype == np.float32 and result.shape == gray.shape
    assert ops.edges.magnitude(gray)[32, 32] == 0


def test_histograms() -> None:
    gray = ops.color.to_gray(rgb_with_disk())
    counts = ops.histogram.histogram(gray)
    assert counts.sum() == gray.size and np.count_nonzero(counts) == 2
    assert ops.histogram.histogram(gray, valid=disk()).sum() == disk().sum()
    assert ops.histogram.cumulative(gray)[-1] == pytest.approx(1)
    assert ops.histogram.equalize(gray).max() == 255
    assert ops.histogram.clahe(gray).shape == gray.shape
    typical = ops.histogram.back_project(gray, counts)
    assert typical[0, 0] == 1 and typical[32, 32] < 1


def test_frequency_filters() -> None:
    rng = np.random.default_rng(1)
    gray = rng.random((32, 32))
    assert np.allclose(ops.frequency.inverse(ops.frequency.spectrum(gray)), gray)
    low, high = ops.frequency.low_pass(gray, 0.1), ops.frequency.high_pass(gray, 0.1)
    assert low.std() < gray.std() and abs(high.mean()) < abs(gray.mean())
    assert ops.frequency.magnitude(gray).shape == gray.shape


def test_inpaint_removes_a_dark_line() -> None:
    image = np.full((32, 32, 3), 200, np.uint8)
    image[16, :] = 0
    line = np.zeros((32, 32), bool)
    line[16, :] = True
    for method in ops.inpaint.Method:
        assert ops.inpaint.inpaint(image, line, method=method)[16, 16].min() > 150
