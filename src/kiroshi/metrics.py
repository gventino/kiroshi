"""Segmentation metrics from boolean masks: pixel confusion counts, overlap scores and HD95."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict

from kiroshi.ops._cv import mask_to_cv
from kiroshi.types import Mask

type Metric = Callable[[Mask, Mask], float]
"""`metric(prediction, reference) -> score`; its name is the function's `__name__`."""

_HD_PERCENTILE = 95


class Confusion(BaseModel):
    """Pixel counts of a prediction against a reference, and the scores derived from them.

    Ratios with an empty denominator follow the usual convention: two empty masks agree perfectly
    (Dice and Jaccard 1), and precision/recall of nothing are 0.
    """

    model_config = ConfigDict(frozen=True)

    tp: int
    fp: int
    fn: int
    tn: int

    @classmethod
    def of(cls, prediction: Mask, reference: Mask) -> Confusion:
        tp = int(np.count_nonzero(prediction & reference))
        fp = int(np.count_nonzero(prediction)) - tp
        fn = int(np.count_nonzero(reference)) - tp
        return cls(tp=tp, fp=fp, fn=fn, tn=prediction.size - tp - fp - fn)

    @property
    def dice(self) -> float:
        return _ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn, empty=1.0)

    @property
    def jaccard(self) -> float:
        return _ratio(self.tp, self.tp + self.fp + self.fn, empty=1.0)

    @property
    def precision(self) -> float:
        return _ratio(self.tp, self.tp + self.fp)

    @property
    def recall(self) -> float:
        """Also called sensitivity or true positive rate."""
        return _ratio(self.tp, self.tp + self.fn)

    @property
    def specificity(self) -> float:
        return _ratio(self.tn, self.tn + self.fp)

    @property
    def accuracy(self) -> float:
        return _ratio(self.tp + self.tn, self.tp + self.tn + self.fp + self.fn)

    def scores(self) -> dict[str, float]:
        names = ("dice", "jaccard", "precision", "recall", "specificity", "accuracy")
        return {name: getattr(self, name) for name in names}

    def __add__(self, other: Confusion) -> Confusion:
        """Pooled counts (micro averaging)."""
        return Confusion(tp=self.tp + other.tp, fp=self.fp + other.fp, fn=self.fn + other.fn, tn=self.tn + other.tn)


def _ratio(numerator: float, denominator: float, empty: float = 0.0) -> float:
    return numerator / denominator if denominator else empty


def dice(prediction: Mask, reference: Mask) -> float:
    return Confusion.of(prediction, reference).dice


def jaccard(prediction: Mask, reference: Mask) -> float:
    return Confusion.of(prediction, reference).jaccard


def precision(prediction: Mask, reference: Mask) -> float:
    return Confusion.of(prediction, reference).precision


def recall(prediction: Mask, reference: Mask) -> float:
    return Confusion.of(prediction, reference).recall


def specificity(prediction: Mask, reference: Mask) -> float:
    return Confusion.of(prediction, reference).specificity


def accuracy(prediction: Mask, reference: Mask) -> float:
    return Confusion.of(prediction, reference).accuracy


def hd95(prediction: Mask, reference: Mask) -> float:
    """95th percentile of the boundary-to-boundary distances, both ways (pixels).

    Two empty masks give 0; exactly one empty mask gives the image diagonal (the worst possible).
    """
    if not (prediction.any() and reference.any()):
        return 0.0 if prediction.any() == reference.any() else float(np.hypot(*prediction.shape[:2]))
    # Distances between points of the union's bounding box stay inside it, so cropping is exact and much cheaper.
    box = _union_box(prediction, reference)
    a, b = prediction[box], reference[box]
    distances = np.concatenate([_distances(a, b), _distances(b, a)])
    return float(np.percentile(distances, _HD_PERCENTILE))


def _union_box(a: Mask, b: Mask) -> tuple[slice, slice]:
    """Bounding box of `a | b` with a one-pixel margin (inside the image)."""
    union = a | b
    rows, cols = np.flatnonzero(union.any(axis=1)), np.flatnonzero(union.any(axis=0))
    return slice(max(rows[0] - 1, 0), rows[-1] + 2), slice(max(cols[0] - 1, 0), cols[-1] + 2)


def _boundary(mask: Mask) -> Mask:
    return mask & ~(cv2.erode(mask_to_cv(mask), np.ones((3, 3), np.uint8)) > 0)


def _distances(source: Mask, target: Mask) -> np.ndarray:
    """Distance from each boundary pixel of `source` to the nearest boundary pixel of `target`."""
    to_target = np.asarray(cv2.distanceTransform(mask_to_cv(~_boundary(target)), cv2.DIST_L2, cv2.DIST_MASK_PRECISE))
    return to_target[_boundary(source)].astype(np.float64)


DEFAULT_METRICS: tuple[Metric, ...] = (dice, jaccard, precision, recall, specificity, hd95)


_FROM_CONFUSION: dict[Metric, str] = {
    dice: "dice",
    jaccard: "jaccard",
    precision: "precision",
    recall: "recall",
    specificity: "specificity",
    accuracy: "accuracy",
}


def evaluate(prediction: Mask, reference: Mask, metrics: Sequence[Metric] = DEFAULT_METRICS) -> dict[str, float]:
    """`{metric name: score}` for one prediction; the pixel counts are computed once for all overlap scores."""
    confusion = Confusion.of(prediction, reference)
    return {metric.__name__: _score(metric, confusion, prediction, reference) for metric in metrics}


def _score(metric: Metric, confusion: Confusion, prediction: Mask, reference: Mask) -> float:
    name = _FROM_CONFUSION.get(metric)
    return getattr(confusion, name) if name is not None else metric(prediction, reference)


def names(metrics: Sequence[Metric]) -> list[str]:
    return [metric.__name__ for metric in metrics]


def pooled(confusions: Mapping[str, Confusion] | Sequence[Confusion]) -> Confusion:
    """Sum of the counts of many images (micro averaging)."""
    values = list(confusions.values()) if isinstance(confusions, Mapping) else list(confusions)
    return sum(values[1:], values[0]) if values else Confusion(tp=0, fp=0, fn=0, tn=0)
