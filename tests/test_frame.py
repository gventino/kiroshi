import numpy as np
import pytest
from pydantic import ValidationError

import kiroshi as ko
from steps import blank


def test_defaults_and_size() -> None:
    frame = blank(4, 6)
    assert frame.mask is None and frame.contour is None and frame.reference is None
    assert frame.extras == {} and frame.meta == {}
    assert frame.size == (6, 4)


def test_rejects_image_with_wrong_dimensions() -> None:
    with pytest.raises(ValidationError, match="2-D or 3-D"):
        ko.Frame(image=np.zeros(5))


@pytest.mark.parametrize("field", ["mask", "reference"])
def test_masks_must_be_boolean_with_the_image_size(field: str) -> None:
    image = np.zeros((4, 6), np.uint8)
    with pytest.raises(ValidationError, match="boolean"):
        ko.Frame.model_validate({"image": image, field: np.zeros((4, 6), np.uint8)})
    with pytest.raises(ValidationError, match="does not match"):
        ko.Frame.model_validate({"image": image, field: np.zeros((3, 6), bool)})


def test_contour_must_be_n_by_2() -> None:
    with pytest.raises(ValidationError, match=r"\(N, 2\)"):
        ko.Frame(image=np.zeros((4, 6)), contour=np.zeros((5, 3)))


def test_replace_does_not_mutate_and_new_mask_drops_contour() -> None:
    contour = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    frame = blank().replace(mask=np.ones((4, 6), bool), contour=contour)
    updated = frame.replace(mask=np.zeros((4, 6), bool))
    assert frame.contour is contour
    assert updated.contour is None
    assert updated.replace(mask=frame.mask, contour=contour).contour is contour


def test_replace_skips_validation_until_validated_is_called() -> None:
    broken = blank().replace(mask=np.zeros((2, 2), bool))
    with pytest.raises(ValidationError):
        broken.validated()


def test_extras_and_meta_are_copied_not_mutated() -> None:
    base = blank()
    with_extra = base.with_extra("channel", np.ones((4, 6)))
    with_meta = with_extra.with_meta(threshold=10)
    assert base.extras == {} and base.meta == {}
    assert with_meta.extra("channel").shape == (4, 6) and with_meta.meta == {"threshold": 10}


def test_missing_extra_lists_available_names() -> None:
    with pytest.raises(KeyError, match="available: \\['channel'\\]"):
        blank().with_extra("channel", np.ones((4, 6))).extra("hair")


def test_frames_compare_by_identity() -> None:
    frame = blank()
    same = frame
    assert frame == same and frame != blank()
    assert len({frame, same}) == 1


def test_frame_is_frozen() -> None:
    frame = blank()
    with pytest.raises(ValidationError):
        frame.image = np.ones((2, 2))  # pyright: ignore[reportAttributeAccessIssue]
