"""The measuring tool must be right before we trust what it measures."""
import pytest

from perception.detector import Box
from perception.metrics import iou, match

pytestmark = pytest.mark.unit


def ped(x1, y1, x2, y2, score=1.0):
    return Box("pedestrian", x1, y1, x2, y2, score)


@pytest.mark.parametrize("other, expected", [
    (ped(0, 0, 10, 10), 1.0),        # same box
    (ped(20, 20, 30, 30), 0.0),      # far apart
    (ped(10, 0, 20, 10), 0.0),       # only touching
    (ped(5, 0, 15, 10), 1 / 3),      # half shared: 50 / 150
])
def test_iou(other, expected):
    assert iou(ped(0, 0, 10, 10), other) == pytest.approx(expected)


def test_two_detections_on_one_person_count_once():
    r = match([ped(0, 0, 10, 40)], [ped(0, 0, 10, 40, 0.9), ped(0, 1, 10, 40, 0.8)], "pedestrian")
    assert (r.hits, len(r.missed), len(r.false_alarms)) == (1, 0, 1)


def test_missed_person_lowers_recall_only():
    r = match([ped(0, 0, 10, 40), ped(50, 0, 60, 40)], [ped(0, 0, 10, 40)], "pedestrian")
    assert (r.recall, r.precision) == (0.5, 1.0)


def test_wrong_group_is_no_hit():
    r = match([Box("vehicle", 0, 0, 10, 40)], [ped(0, 0, 10, 40)], "pedestrian")
    assert (r.hits, len(r.false_alarms)) == (0, 1)


def test_small_labels_are_not_judged():
    small = ped(0, 0, 10, 20)
    assert match([small], [], "pedestrian", min_height=24).missed == []
    assert match([small], [small], "pedestrian", min_height=24).false_alarms == []


def test_no_objects_gives_no_score():
    r = match([], [], "pedestrian")
    assert r.recall is None and r.precision is None
