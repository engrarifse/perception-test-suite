"""Labelled images in YOLO format: class, centre x, centre y, width, height (all 0 to 1)."""
from pathlib import Path

import cv2

from .detector import GROUPS, Box

DATA = Path(__file__).parent.parent / "data" / "coco128"


def label_files(folder=DATA):
    return sorted((Path(folder) / "labels").rglob("*.txt"))


def image_path(label_file):
    return label_file.parents[2] / "images" / label_file.parent.name / f"{label_file.stem}.jpg"


def load(folder=DATA):
    """Return a list of (name, image, labels) for images with a pedestrian or vehicle.

    Labels without an image are skipped here. tests/test_data.py reports them.
    """
    items = []
    for label_file in label_files(folder):
        if not image_path(label_file).exists():
            continue
        image = cv2.imread(str(image_path(label_file)))
        h, w = image.shape[:2]
        labels = []
        for line in label_file.read_text().splitlines():
            c, cx, cy, bw, bh = (float(v) for v in line.split()[:5])
            if int(c) in GROUPS:
                labels.append(Box(GROUPS[int(c)], (cx - bw / 2) * w, (cy - bh / 2) * h,
                                  (cx + bw / 2) * w, (cy + bh / 2) * h))
        if labels:
            items.append((label_file.stem, image, labels))
    if not items:
        raise FileNotFoundError("No images found. Run: python scripts/download_data.py")
    return items
