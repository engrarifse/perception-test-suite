import statistics
import time

import numpy as np
import pytest

from perception.metrics import iou

from conftest import REQ, cases


@pytest.mark.accuracy
@pytest.mark.parametrize("rule", cases("accuracy"))
def test_accuracy(rule, evaluate, record_property):
    result = evaluate("normal")[rule["group"]]
    value = getattr(result, rule["metric"])
    record_property("measured", round(value, 3))
    assert value >= rule["at_least"], f"{rule['group']} {rule['metric']} is {value:.3f}"


@pytest.mark.robustness
@pytest.mark.parametrize("rule", cases("robustness"))
def test_recall_in_bad_conditions(rule, evaluate, record_property):
    normal = evaluate("normal")["pedestrian"].recall
    bad = evaluate(rule["condition"])["pedestrian"].recall
    record_property("loss", round(normal - bad, 3))
    assert normal - bad <= rule["max_loss"], f"recall falls from {normal:.3f} to {bad:.3f} ({rule['condition']})"


@pytest.mark.robustness
def test_same_image_gives_same_result(detector, images):
    image = images[0][1]
    assert detector.detect(image) == detector.detect(image)


@pytest.mark.robustness
@pytest.mark.parametrize("value", [0, 128, 255])
def test_empty_image_has_no_objects(detector, value):
    assert detector.detect(np.full((480, 640, 3), value, np.uint8)) == []


@pytest.mark.robustness
@pytest.mark.parametrize("shape", [(100, 1000), (1000, 100), (32, 32), (1080, 1920)])
def test_unusual_image_sizes(detector, shape):
    h, w = shape
    image = np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8)
    for box in detector.detect(image, confidence=0.05):
        assert 0 <= box.x1 < box.x2 <= w and 0 <= box.y1 < box.y2 <= h


@pytest.mark.robustness
def test_boxes_fit_the_original_image_size(detector, images):
    """The same picture at half size must give the same boxes, scaled by one half."""
    import cv2
    checked = 0
    for _, image, _ in images[:20]:
        half = cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        sure = [b for b in detector.detect(image, 0.8) if b.height > 100]
        found = detector.detect(half, 0.3)
        for b in sure:
            small = type(b)(b.group, b.x1 / 2, b.y1 / 2, b.x2 / 2, b.y2 / 2)
            assert any(iou(small, f) > 0.7 and f.group == b.group for f in found)
            checked += 1
    assert checked >= 10


@pytest.mark.performance
@pytest.mark.parametrize("rule", cases("performance"))
def test_speed(rule, detector, images, record_property):
    detector.detect(images[0][1])  # warm up
    times = []
    for _, image, _ in images[:30]:
        start = time.perf_counter()
        detector.detect(image)
        times.append((time.perf_counter() - start) * 1000)
    median = statistics.median(times)
    record_property("median_ms", round(median, 1))
    assert median <= rule["at_most"]


@pytest.mark.regression
def test_not_worse_than_baseline(evaluate):
    """PER-030: a new version must not lose quality against the saved one."""
    import json
    from conftest import ROOT
    baseline = json.loads((ROOT / "baseline.json").read_text())
    allowed = REQ["regression"]["PER-030"]["max_loss"]
    worse = {}
    for name, old in baseline.items():
        condition, group, metric = name.split("/")
        new = getattr(evaluate(condition)[group], metric)
        if new < old - allowed:
            worse[name] = f"{old:.3f} to {new:.3f}"
    assert worse == {}
