import numpy as np
import pytest

from kiroshi import metrics
from shapes import disk


def test_confusion_counts_and_scores() -> None:
    prediction = np.array([[1, 1, 0, 0]], bool)
    reference = np.array([[1, 0, 1, 0]], bool)
    confusion = metrics.Confusion.of(prediction, reference)
    assert (confusion.tp, confusion.fp, confusion.fn, confusion.tn) == (1, 1, 1, 1)
    assert confusion.scores() == {
        "dice": 0.5,
        "jaccard": pytest.approx(1 / 3),
        "precision": 0.5,
        "recall": 0.5,
        "specificity": 0.5,
        "accuracy": 0.5,
    }


def test_empty_masks_follow_the_conventions() -> None:
    empty = np.zeros((4, 4), bool)
    assert metrics.dice(empty, empty) == 1.0 and metrics.jaccard(empty, empty) == 1.0
    assert metrics.precision(empty, empty) == 0.0 and metrics.hd95(empty, empty) == 0.0
    assert metrics.hd95(np.zeros((16, 16), bool), disk(16, 4)) == pytest.approx(np.hypot(16, 16))


def test_functions_agree_with_confusion() -> None:
    a, b = disk(64, 16), disk(64, 16, (32, 36))
    confusion = metrics.Confusion.of(a, b)
    assert metrics.dice(a, b) == confusion.dice and metrics.recall(a, b) == confusion.recall
    assert metrics.specificity(a, b) == confusion.specificity and metrics.accuracy(a, b) == confusion.accuracy


def test_hd95_of_shifted_disks_is_the_shift() -> None:
    assert metrics.hd95(disk(64, 16), disk(64, 16)) == 0.0
    assert metrics.hd95(disk(64, 16), disk(64, 16, (32, 36))) == pytest.approx(4, abs=0.5)


def test_evaluate_and_pooling() -> None:
    a, b = disk(64, 16), disk(64, 12)
    scores = metrics.evaluate(a, b)
    assert list(scores) == ["dice", "jaccard", "precision", "recall", "specificity", "hd95"]
    assert metrics.names([metrics.dice, metrics.hd95]) == ["dice", "hd95"]
    one = metrics.Confusion.of(a, b)
    assert metrics.pooled([one, one]).tp == 2 * one.tp == metrics.pooled({"x": one, "y": one}).tp
    assert metrics.pooled([]).tp == 0
