"""YOLOX-tiny object detector (ONNX). This is the software under test."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime

MODEL = Path(__file__).parent.parent / "models" / "yolox_tiny.onnx"
SIZE = 416

# COCO class number -> group used in the requirements
GROUPS = {0: "pedestrian", 2: "vehicle", 5: "vehicle", 7: "vehicle"}  # person; car, bus, truck


@dataclass(frozen=True)
class Box:
    group: str
    x1: float
    y1: float
    x2: float
    y2: float
    score: float = 1.0

    @property
    def height(self):
        return self.y2 - self.y1


class Detector:
    def __init__(self, model=MODEL):
        if not Path(model).exists():
            raise FileNotFoundError("Model not found. Run: python scripts/download_data.py")
        self.session = onnxruntime.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        cells, strides = [], []
        for stride in (8, 16, 32):
            n = SIZE // stride
            x, y = np.meshgrid(np.arange(n), np.arange(n))
            cells.append(np.stack([x, y], axis=2).reshape(-1, 2))
            strides.append(np.full((n * n, 1), stride))
        self.cells = np.concatenate(cells)
        self.strides = np.concatenate(strides)

    def detect(self, image, confidence=0.30, nms_iou=0.45):
        """Return the pedestrians and vehicles found in a BGR image."""
        h, w = image.shape[:2]
        scale = min(SIZE / h, SIZE / w)
        small = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))))
        canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
        canvas[:small.shape[0], :small.shape[1]] = small
        blob = canvas.transpose(2, 0, 1)[None].astype(np.float32)
        out = self.session.run(None, {self.input_name: blob})[0][0]

        centre = (out[:, :2] + self.cells) * self.strides
        size = np.exp(out[:, 2:4]) * self.strides
        scores = out[:, 4:5] * out[:, 5:]
        found = []
        for group in ("pedestrian", "vehicle"):
            ids = [c for c, g in GROUPS.items() if g == group]
            best = scores[:, ids].max(axis=1)
            keep = best >= confidence
            if not keep.any():
                continue
            corner, wh, s = (centre[keep] - size[keep] / 2) / scale, size[keep] / scale, best[keep]
            rects = np.hstack([corner, wh]).tolist()
            for i in np.array(cv2.dnn.NMSBoxes(rects, s.tolist(), confidence, nms_iou)).flatten():
                x, y, bw, bh = rects[i]
                found.append(Box(group, max(0.0, x), max(0.0, y), min(float(w), x + bw),
                                 min(float(h), y + bh), float(s[i])))
        return found
