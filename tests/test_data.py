"""Checks on the labelled images. Wrong data makes every later result wrong."""
import pytest

from perception import dataset

pytestmark = pytest.mark.unit

# Found on the first run: the public dataset ships these labels without an image.
KNOWN_MISSING = {"000000000656", "000000000659"}


@pytest.fixture(scope="module")
def files():
    found = dataset.label_files()
    assert found, "No labels found. Run: python scripts/download_data.py"
    return found


def test_every_label_file_has_an_image(files):
    missing = {f.stem for f in files if not dataset.image_path(f).exists()}
    assert missing == KNOWN_MISSING


def test_label_boxes_lie_inside_the_image(files):
    wrong = []
    for f in files:
        for number, line in enumerate(f.read_text().splitlines(), 1):
            _, cx, cy, w, h = (float(v) for v in line.split())
            inside = min(cx - w / 2, cy - h / 2) > -0.001 and max(cx + w / 2, cy + h / 2) < 1.001
            if not (inside and w > 0 and h > 0):
                wrong.append(f"{f.name}:{number}")
    assert wrong == []


def test_no_label_appears_twice(files):
    assert [f.name for f in files if len(set(f.read_text().splitlines())) < len(f.read_text().splitlines())] == []
