from pathlib import Path

import pytest
import yaml

from perception import dataset
from perception.conditions import CONDITIONS
from perception.detector import Detector
from perception.metrics import Result, match

ROOT = Path(__file__).parent.parent
REQ = yaml.safe_load((ROOT / "requirements_perception.yaml").read_text(encoding="utf-8"))


def cases(section):
    """One pytest case for each requirement, named after its ID."""
    out = []
    for req_id, rule in REQ[section].items():
        marks = []
        if "known_finding" in rule:
            # strict: the build also fails if the problem disappears, so the entry gets removed
            marks.append(pytest.mark.xfail(strict=True, reason=f"Known finding: {rule['known_finding']}"))
        out.append(pytest.param(rule, id=req_id, marks=marks))
    return out


@pytest.fixture(scope="session")
def settings():
    return REQ["settings"]


@pytest.fixture(scope="session")
def detector():
    return Detector()


@pytest.fixture(scope="session")
def images():
    return dataset.load()


@pytest.fixture(scope="session")
def evaluate(detector, images, settings):
    """evaluate("night") returns the Result for each group. Each condition runs once."""
    cache = {}

    def run(condition="normal"):
        if condition not in cache:
            change = CONDITIONS.get(condition, lambda image: image)
            total = {"pedestrian": Result(), "vehicle": Result()}
            for _, image, labels in images:
                found = detector.detect(change(image), settings["confidence"])
                for group in total:
                    total[group] += match(labels, found, group, settings["iou"], settings["min_height_px"])
            cache[condition] = total
        return cache[condition]

    return run
