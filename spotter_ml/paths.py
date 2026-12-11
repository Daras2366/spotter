"""Stable paths for locally stored runtime model artifacts."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POSE_LITE = ROOT / "models" / "pose_landmarker_lite.task"
