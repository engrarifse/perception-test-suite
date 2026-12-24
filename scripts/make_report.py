"""Write baseline.json and reports/findings.md, and save pictures of missed pedestrians.

    python scripts/make_report.py              report only
    python scripts/make_report.py --baseline   also replace the saved baseline
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from perception import dataset  # noqa: E402
from perception.conditions import CONDITIONS  # noqa: E402
from perception.detector import Detector  # noqa: E402
from perception.metrics import Result, match  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--baseline", action="store_true")
args = parser.parse_args()

cfg = yaml.safe_load((ROOT / "requirements_perception.yaml").read_text(encoding="utf-8"))["settings"]
detector, images = Detector(), dataset.load()
pictures = ROOT / "reports" / "missed"
pictures.mkdir(parents=True, exist_ok=True)
baseline = {}
lines = ["| Condition | Group | Objects | Recall | Precision |", "|---|---|---|---|---|"]

for name, change in {"normal": lambda image: image, **CONDITIONS}.items():
    total = {"pedestrian": Result(), "vehicle": Result()}
    worst = []
    for image_name, image, labels in images:
        changed = change(image)
        found = detector.detect(changed, cfg["confidence"])
        for group in total:
            r = match(labels, found, group, cfg["iou"], cfg["min_height_px"])
            total[group] += r
            if group == "pedestrian" and r.missed:
                # copy: drawing on the original would spoil the next conditions
                worst.append((max(b.height for b in r.missed), image_name, changed.copy(), r.missed, found))
    for group, r in total.items():
        lines.append(f"| {name} | {group} | {r.hits + len(r.missed)} | {r.recall:.3f} | {r.precision:.3f} |")
        if group == "pedestrian":  # 18 vehicles are too few: one object already changes the score by 0.06
            baseline[f"{name}/{group}/recall"] = round(r.recall, 4)
            baseline[f"{name}/{group}/precision"] = round(r.precision, 4)
    for _, image_name, picture, missed, found in sorted(worst, key=lambda w: -w[0])[:3]:
        for boxes, colour in ((found, (0, 200, 0)), (missed, (0, 0, 255))):  # green found, red missed
            for b in boxes:
                cv2.rectangle(picture, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), colour, 2)
        cv2.imwrite(str(pictures / f"{name}_{image_name}.jpg"), picture)

(ROOT / "reports" / "findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
if args.baseline:
    (ROOT / "baseline.json").write_text(json.dumps(baseline, indent=2) + "\n")
    print("\nbaseline.json was replaced")
