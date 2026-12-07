import numpy as np
import pytest

from kiroshi import ops
from kiroshi.types import Mask
from shapes import disk, rgb_with_disk


def two_blobs() -> Mask:
    return disk(64, 6, (10, 10)) | disk(64, 12, (40, 40))


def test_components_largest_and_remove_small() -> None:
    found = ops.regions.components(two_blobs())
    assert found.count == 2 and sorted(found.areas.tolist()) == [113, 441]
    largest = ops.regions.largest(two_blobs())
    assert largest[40, 40] and not largest[10, 10]
    assert ops.regions.remove_small(two_blobs(), 200).sum() == 441
    assert not ops.regions.largest(np.zeros((8, 8), bool)).any()


def test_fill_holes_keeps_the_outside() -> None:
    ring = disk(64, 20) & ~disk(64, 8)
    filled = ops.regions.fill_holes(ring)
    assert filled.sum() == disk(64, 20).sum() and not filled[0, 0]
    assert not ops.regions.fill_holes(np.zeros((8, 8), bool)).any()


def test_central_picks_the_component_closest_to_the_center() -> None:
    mask = disk(64, 10, (32, 32)) | disk(64, 14, (12, 12))
    central = ops.regions.central(mask)
    assert central[32, 32] and not central[12, 12]
    assert ops.regions.central(mask, min_fraction=0.9)[12, 12]


def test_contour_measures() -> None:
    contour = ops.contour.find(disk(64, 16))
    assert contour is not None and contour.shape[1] == 2
    assert ops.contour.area(contour) == pytest.approx(np.pi * 16**2, rel=0.1)  # through pixel centers: a bit smaller
    assert ops.contour.perimeter(contour) == pytest.approx(2 * np.pi * 16, rel=0.1)
    assert ops.contour.centroid(contour) == pytest.approx((32, 32), abs=0.5)
    assert ops.contour.bounding_box(contour) == (16, 16, 33, 33)
    assert len(ops.contour.find_all(two_blobs())) == 2 and ops.contour.find(np.zeros((4, 4), bool)) is None
    assert len(ops.contour.approximate(contour, 2)) < len(contour)
    assert ops.contour.area(ops.contour.convex_hull(contour)) >= ops.contour.area(contour)


def test_resample_and_smoothing() -> None:
    contour = ops.contour.find(disk(64, 16))
    assert contour is not None
    resampled = ops.contour.resample(contour, 128)
    spacing = np.linalg.norm(np.diff(resampled, axis=0), axis=1)
    assert len(resampled) == 128 and spacing.std() < 0.05 * spacing.mean()
    fourier = ops.contour.smooth_fourier(resampled, 2)
    gaussian = ops.contour.smooth_gaussian(resampled, 4)
    assert ops.contour.area(fourier) == pytest.approx(ops.contour.area(resampled), rel=0.02)
    assert ops.contour.area(gaussian) < ops.contour.area(resampled)
    filled = ops.contour.to_mask(fourier, (64, 64))
    assert filled.sum() == pytest.approx(disk(64, 16).sum(), rel=0.05)


def test_geometry() -> None:
    image, mask = rgb_with_disk(), disk()
    assert ops.geometry.resize(image, (32, 16)).shape == (16, 32, 3)
    assert ops.geometry.standardize(image, 128).shape == (128, 128, 3)
    small_mask = ops.geometry.scale(mask, 0.5)
    assert small_mask.dtype == np.bool_ and small_mask.shape == (32, 32)
    assert ops.geometry.crop(image, (-5, 10, 20, 8)).shape == (8, 15, 3)
    assert ops.geometry.pad(mask, 2).shape == (68, 68) and ops.geometry.pad(mask, 2).dtype == np.bool_
    flipped = ops.geometry.flip(np.arange(6).reshape(2, 3), horizontal=True, vertical=True)
    assert flipped.tolist() == [[5, 4, 3], [2, 1, 0]]
    rotated = ops.geometry.rotate(mask, 90)
    assert rotated.dtype == np.bool_ and abs(int(rotated.sum()) - int(mask.sum())) < 10
    shift = np.array([[1, 0, 5], [0, 1, 0]], np.float64)
    assert ops.geometry.warp_affine(mask, shift)[32, 32 + 5]
    assert ops.geometry.warp_perspective(image, np.eye(3)).shape == image.shape


def test_transforms() -> None:
    assert ops.transforms.distance(disk(64, 16))[32, 32] == pytest.approx(16, abs=1)
    edges = np.zeros((64, 64), bool)
    edges[32, 5:60] = True
    lines = ops.transforms.hough_lines(edges, votes=20)
    assert len(lines) >= 1 and abs(int(lines[0][1]) - 32) <= 1
    circles = ops.transforms.hough_circles(ops.color.to_gray(rgb_with_disk(128, 30)), votes=15, radii=(20, 40))
    assert len(circles) >= 1 and circles[0][2] == pytest.approx(30, abs=4)
    markers = np.zeros((64, 64), np.int32)
    markers[32, 32], markers[2, 2] = 1, 2
    labels = ops.transforms.watershed(rgb_with_disk(), markers)
    assert labels[32, 32] == 1 and labels[2, 2] == 2
    image = ops.color.to_gray(rgb_with_disk())
    template = image[20:44, 20:44].copy()
    assert ops.transforms.best_match(image, template)[:2] == (20, 20)
    assert ops.transforms.best_match(image, template, ops.transforms.Matching.SQUARED_DIFFERENCE)[:2] == (20, 20)


def test_features_match_a_shifted_image() -> None:
    rng = np.random.default_rng(3)
    texture = (rng.random((200, 200)) * 255).astype(np.uint8)
    texture = ops.filters.gaussian(texture, 1.5)
    shifted = np.roll(texture, (7, 11), axis=(0, 1))
    for detector in ops.features.Detector:
        a, b = ops.features.detect(texture, detector), ops.features.detect(shifted, detector)
        pairs = ops.features.match(a, b)
        assert len(pairs) > 10, detector
        offsets = b.points[pairs[:, 1]] - a.points[pairs[:, 0]]
        assert np.median(offsets, axis=0) == pytest.approx((11, 7), abs=1)
    a, b = ops.features.detect(texture), ops.features.detect(shifted)
    pairs = ops.features.match(a, b)
    matrix, inliers = ops.features.homography(a.points[pairs[:, 0]], b.points[pairs[:, 1]])
    assert matrix[:2, 2] == pytest.approx((11, 7), abs=1) and inliers.mean() > 0.5


def test_draw_returns_new_rgb_images() -> None:
    gray = np.zeros((32, 32), np.uint8)
    for drawn in (
        ops.draw.line(gray, (0, 0), (31, 31)),
        ops.draw.rectangle(gray, (4, 4, 10, 10)),
        ops.draw.circle(gray, (16, 16), 8),
        ops.draw.polyline(gray, np.array([[2.0, 2.0], [20.0, 2.0], [20.0, 20.0]])),
        ops.draw.text(gray, "ko", (2, 28)),
        ops.draw.outline(gray, disk(32, 8)),
    ):
        assert drawn.shape == (32, 32, 3) and drawn.any()
    assert not gray.any()
    painted = ops.draw.overlay(gray, disk(32, 8), ops.draw.Palette.WHITE, alpha=1.0)
    assert painted[16, 16].tolist() == [255, 255, 255] and painted[0, 0].tolist() == [0, 0, 0]


def test_touching_border() -> None:
    mask = disk(64, 6, (2, 2)) | disk(64, 8, (32, 32))
    border = ops.regions.touching_border(mask)
    assert border[2, 2] and not border[32, 32]
    assert not ops.regions.touching_border(np.zeros((8, 8), bool)).any()


def test_moments_of_an_ellipse() -> None:
    y, x = np.ogrid[:128, :128]
    ellipse = ((x - 60) / 40.0) ** 2 + ((y - 70) / 15.0) ** 2 <= 1
    found = ops.regions.moments(ellipse)
    assert found.centroid == pytest.approx((60, 70), abs=0.5)
    assert found.orientation == pytest.approx(0, abs=0.01)
    assert found.axes == pytest.approx((80, 30), rel=0.05)
    assert ops.regions.moments(ellipse.T).orientation == pytest.approx(np.pi / 2, abs=0.01)
    with pytest.raises(ValueError, match="empty"):
        ops.regions.moments(np.zeros((4, 4), bool))


def test_align_puts_the_major_axis_horizontal() -> None:
    y, x = np.ogrid[:128, :128]
    tilted = ops.geometry.rotate(((x - 64) / 40.0) ** 2 + ((y - 64) / 12.0) ** 2 <= 1, 35)
    aligned = ops.regions.align(tilted)
    assert aligned.shape[0] == aligned.shape[1] and aligned.shape[0] % 2 == 1
    found = ops.regions.moments(aligned)
    center = (aligned.shape[0] - 1) / 2
    assert found.orientation == pytest.approx(0, abs=0.02) and found.centroid == pytest.approx((center, center), abs=1)
    assert abs(int(aligned.sum()) - int(tilted.sum())) < 0.03 * tilted.sum()
