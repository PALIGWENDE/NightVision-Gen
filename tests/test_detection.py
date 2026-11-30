import pytest

from nightvision.data.exdark import Box
from nightvision.evaluation.detection import (
    Detection,
    average_precision,
    evaluate_detections,
    iou,
)


def test_iou():
    a = Box("car", 0, 0, 10, 10)
    assert iou(a, a) == pytest.approx(1.0)
    assert iou(a, Box("car", 5, 0, 15, 10)) == pytest.approx(50 / 150)
    assert iou(a, Box("car", 20, 20, 30, 30)) == 0.0


def test_perfect_detection():
    truths = {"img": [Box("car", 0, 0, 10, 10), Box("person", 20, 20, 30, 40)]}
    preds = {
        "img": [
            Detection("car", 0.9, 0, 0, 10, 10),
            Detection("person", 0.8, 20, 20, 30, 40),
        ]
    }
    report = evaluate_detections(preds, truths)
    assert report.mean_ap == pytest.approx(1.0)
    assert report.mean_recall == pytest.approx(1.0)
    assert set(report.per_class) == {"car", "person"}


def test_missed_and_false_positive():
    truths = {"a": [Box("car", 0, 0, 10, 10)], "b": [Box("car", 0, 0, 10, 10)]}
    preds = {
        "a": [Detection("car", 0.9, 0, 0, 10, 10)],
        "b": [Detection("car", 0.95, 50, 50, 60, 60)],
    }
    report = evaluate_detections(preds, truths)
    assert report.mean_recall == pytest.approx(0.5)
    assert 0 < report.mean_ap < 1


def test_duplicate_detection_counts_once():
    matches = [(0.9, True), (0.8, False)]
    ap, recall = average_precision(matches, n_truths=1)
    assert ap == pytest.approx(1.0)
    assert recall == pytest.approx(1.0)


def test_no_detections():
    report = evaluate_detections({}, {"a": [Box("dog", 0, 0, 1, 1)]})
    assert report.mean_ap == 0.0 and report.mean_recall == 0.0


def test_empty_truths():
    assert evaluate_detections({}, {}).mean_ap == 0.0
