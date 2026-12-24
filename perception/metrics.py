"""Matching of detections to labels, and recall and precision."""
from dataclasses import dataclass, field


def iou(a, b):
    """Overlap of two boxes: shared area divided by total area."""
    w = min(a.x2, b.x2) - max(a.x1, b.x1)
    h = min(a.y2, b.y2) - max(a.y1, b.y1)
    if w <= 0 or h <= 0:
        return 0.0
    shared = w * h
    total = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - shared
    return shared / total


@dataclass
class Result:
    hits: int = 0
    missed: list = field(default_factory=list)
    false_alarms: list = field(default_factory=list)

    @property
    def recall(self):
        n = self.hits + len(self.missed)
        return self.hits / n if n else None

    @property
    def precision(self):
        n = self.hits + len(self.false_alarms)
        return self.hits / n if n else None

    def __add__(self, other):
        return Result(self.hits + other.hits, self.missed + other.missed,
                      self.false_alarms + other.false_alarms)


def match(labels, detections, group, min_iou=0.5, min_height=0):
    """Match each detection to at most one label, best score first.

    Labels lower than min_height are not judged: missing them is no error,
    and finding them is no false alarm.
    """
    labels = [b for b in labels if b.group == group]
    judged = [b for b in labels if b.height >= min_height]
    small = [b for b in labels if b.height < min_height]
    free, result = list(judged), Result()
    for det in sorted((d for d in detections if d.group == group), key=lambda d: -d.score):
        best = max(free, key=lambda b: iou(det, b), default=None)
        if best is not None and iou(det, best) >= min_iou:
            free.remove(best)
            result.hits += 1
        elif not any(iou(det, b) >= min_iou for b in small):
            result.false_alarms.append(det)
    result.missed = free
    return result
