"""Small offline verification figures; generated files stay Git-ignored."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp
import pandas as pd

from offline.annotations import RepAnnotation
from spotter_ml.core.pose_detector import PoseFrame, normalized_to_pixel


def save_overlay(frame, pose: PoseFrame, path: Path, threshold: float = 0.6) -> None:
    output = frame.copy()
    height, width = output.shape[:2]
    points = [normalized_to_pixel(lm.x, lm.y, width, height)
              if lm.visibility is not None and lm.visibility >= threshold else None
              for lm in pose.normalized]
    points.extend([None] * (33 - len(points)))
    for edge in mp.tasks.vision.PoseLandmarksConnections.POSE_LANDMARKS:
        if points[edge.start] is not None and points[edge.end] is not None:
            cv2.line(output, points[edge.start], points[edge.end], (0, 220, 0), 2)
    for point in points:
        if point is not None:
            cv2.circle(output, point, 3, (0, 255, 255), -1)
    cv2.putText(output, f"frame {pose.timestamp_ms} ms", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), output):
        raise OSError(f"Could not save overlay: {path}")


def save_feature_plot(table: pd.DataFrame, annotations: list[RepAnnotation], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 4))
    for name in ("left_knee_angle", "right_knee_angle", "left_hip_angle", "right_hip_angle"):
        ax.plot(table["timestamp_ms"] / 1000, table[name], label=name, linewidth=1)
    for item in annotations:
        ax.axvspan(item.first_frame / 30, (item.last_frame + 1) / 30,
                   color="#777777", alpha=0.07)
        ax.axvline(item.first_frame / 30, color="#555555", alpha=0.28, linewidth=0.7)
    ax.set(xlabel="Source time (s)", ylabel="2D angle (degrees)",
           title="Raw squat features and source repetition intervals")
    ax.legend(ncol=4, fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
