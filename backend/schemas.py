"""Wire schema for one browser frame and its source-specific squat result."""

from typing import Literal

from pydantic import BaseModel, Field


class FrameHeader(BaseModel):
    type: Literal["frame"]
    frame_id: str = Field(min_length=1, max_length=64)
    timestamp_ms: int = Field(ge=0)


class PoseLandmark(BaseModel):
    x: float
    y: float
    z: float
    visibility: float | None
    presence: float | None


class DetectorResult(BaseModel):
    state: Literal["waiting", "observing", "prediction", "unavailable", "unsupported_view"]
    label: str | None
    reason: str | None
    score: float | None
    score_description: str | None
    source: str
    model: str
    observation_unit: Literal["completed_repetition", "movement_window"]
    rep_id: int | None
    window_id: int | None


class CompletedRep(BaseModel):
    rep_id: int
    timestamp_ms: int
    duration_ms: int | None
    pose_samples: int
    window_id: int | None
    depth: DetectorResult


class InferenceResult(BaseModel):
    type: Literal["result"]
    session_id: str
    frame_id: str
    timestamp_ms: int
    processing_ms: float
    frame_width: int
    frame_height: int
    pose_detected: bool
    tracking_status: str
    view_status: str
    position_hint: str
    landmarks: list[PoseLandmark]
    repetitions: int
    partial_attempts: int
    phase: str
    detectors: dict[Literal["depth", "back", "heel"], DetectorResult]
    completed_rep: CompletedRep | None
    latest_completed_rep: CompletedRep | None
