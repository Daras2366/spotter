"""Conservative 2D pose check for the experimental side-view squat models."""

from collections import deque
import math


def classify_view(pose, width: int, height: int) -> str:
    """Return SIDE_LEFT, SIDE_RIGHT, FRONT, AMBIGUOUS or NO_POSE."""
    if not pose.detected or len(pose.normalized) != 33:
        return "NO_POSE"
    pts = pose.normalized
    needed = (0, 11, 12, 23, 24)
    if any(p.visibility is None or p.visibility < .6 or not (0 <= p.x <= 1 and 0 <= p.y <= 1)
           for p in (pts[i] for i in needed)):
        return "AMBIGUOUS"
    ratio = width / height
    def xy(i):
        return pts[i].x * ratio, pts[i].y
    shoulder = tuple((a + b) / 2 for a, b in zip(xy(11), xy(12)))
    hip = tuple((a + b) / 2 for a, b in zip(xy(23), xy(24)))
    torso = math.dist(shoulder, hip)
    if torso < .05:
        return "AMBIGUOUS"
    shoulder_span = math.dist(xy(11), xy(12)) / torso
    hip_span = math.dist(xy(23), xy(24)) / torso
    nose_offset = (xy(0)[0] - shoulder[0]) / torso
    if shoulder_span >= .62:
        return "FRONT"
    if shoulder_span <= .35 and hip_span <= .32 and abs(nose_offset) >= .12:
        return "SIDE_RIGHT" if nose_offset > 0 else "SIDE_LEFT"
    return "AMBIGUOUS"


class ViewEligibility:
    def __init__(self):
        self.history = deque(maxlen=5)
        self.current = "AMBIGUOUS"

    def reset(self):
        self.history.clear()
        self.current = "AMBIGUOUS"

    def update(self, pose, width: int, height: int) -> str:
        raw = classify_view(pose, width, height)
        if raw == "NO_POSE":
            self.reset()
            self.current = "NO_POSE"
            return self.current
        self.history.append(raw)
        self.current = raw if raw != "AMBIGUOUS" and self.history.count(raw) >= 3 else "AMBIGUOUS"
        return self.current

    @property
    def side(self) -> bool:
        return self.current in ("SIDE_LEFT", "SIDE_RIGHT")
