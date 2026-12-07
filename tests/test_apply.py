import numpy as np
import pytest

import kiroshi as ko
from kiroshi import ops
from shapes import frame_with_disk


def test_apply_defaults_to_image_in_and_out() -> None:
    frame = frame_with_disk()
    gray = ko.apply(ops.color.to_gray)(frame)
    assert gray.image.ndim == 2 and frame.image.ndim == 3
    assert ko.apply(ops.color.to_gray).name == "to_gray"


def test_apply_reads_and_writes_other_fields() -> None:
    pipeline = ko.Pipeline.linear(
        [
            ko.apply(ops.color.channel, name=ops.color.Channel.SATURATION).on("image", into="extras.saturation"),
            ko.apply(ops.threshold.otsu).on("extras.saturation", into="mask"),
            ko.apply(ops.morph.closing, size=5).on("mask"),
            ko.apply(ops.contour.find).on("mask", into="contour"),
            ko.apply(ops.contour.area).on("contour", into="meta.area"),
        ]
    )
    result = pipeline(frame_with_disk())
    assert result.mask is not None and result.contour is not None
    assert result.meta["area"] == pytest.approx(np.pi * 16**2, rel=0.1)


def test_apply_with_several_inputs() -> None:
    frame = frame_with_disk().replace(mask=np.zeros((64, 64), bool))
    result = ko.apply(ops.draw.overlay, alpha=1.0).on("image", "mask")(frame)
    assert np.array_equal(result.image, frame.image)


def test_bad_arguments_fail_when_building() -> None:
    with pytest.raises(TypeError, match="gaussian"):
        ko.apply(ops.filters.gaussian, sigmaa=2)
    with pytest.raises(TypeError, match="to_gray"):
        ko.apply(ops.color.to_gray).on("image", "mask", into="image")
    with pytest.raises(ValueError, match="invalid field"):
        ko.apply(ops.color.to_gray).on("pixels")


def test_apply_flags_names_and_repr() -> None:
    step = ko.apply(ops.filters.gaussian, sigma=2).named("blur").with_flag("blur")
    assert (step.name, step.flag) == ("blur", "blur")
    assert repr(step) == "apply(blur(sigma=2): image -> image)"
    frame = frame_with_disk()
    assert ko.run(step, frame, flags={"blur": False}).image is frame.image


def test_optional_inputs_read_as_none_when_missing() -> None:
    step = ko.apply(ops.threshold.otsu).on("extras.gray", "extras.valid?", into="mask")
    gray = ops.color.to_gray(frame_with_disk().image)
    frame = ko.Frame(image=gray).with_extra("gray", gray)
    everywhere = step(frame).mask
    left = np.zeros(gray.shape, bool)
    left[:, :32] = True
    only_left = step(frame.with_extra("valid", left)).mask
    assert everywhere is not None and only_left is not None
    assert everywhere[:, 32:].any() and not only_left[:, 32:].any()
    with pytest.raises(ValueError, match="invalid field"):
        ko.apply(ops.color.to_gray).on("image", into="mask?")
