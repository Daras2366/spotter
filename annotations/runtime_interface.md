# Proposed shared runtime boundary (design only, Phase 8A)

The live curl prototype is unchanged. This document proposes small typed messages and checks for a later common Python runtime; **none of these classes or a model loader is implemented yet**. The data path is `camera or recorded-frame replay -> PoseDetector -> pose/view quality -> exercise-specific features -> causal rep tracker -> completed-rep segmentation -> optional form model -> feedback or abstention`. Recorded replay should pass the same unmirrored BGR frames and original timestamps as live capture. Mirroring remains a display-only transform. All stages may use only current/past observations; post-rep form assessment may use the completed segment.

```python
from dataclasses import dataclass
from typing import Literal, Mapping

Exercise = Literal["squat", "curl", "shoulder_press"]
View = Literal["front", "side", "diagonal"]
Arm = Literal["left", "right", "bilateral"]
TriState = Literal["present", "absent", "unknown"]

@dataclass(frozen=True)
class SessionConfig:
    exercise: Exercise              # manually selected; no automatic exercise claim
    variant: str                    # e.g. bodyweight or standing_dumbbell
    view: View                      # manually declared, then quality-checked
    feature_schema_version: str

@dataclass(frozen=True)
class FeatureObservation:
    video_id: str | None            # stable replay source ID; absent for live camera
    timestamp_s: float              # source/monotonic time, never frame-count time
    pose_schema_version: str        # MediaPipe landmark order/model identity
    feature_schema_version: str
    values: tuple[float | None, ...] # ordered raw feature values, None means missing
    valid: tuple[bool, ...]          # same length/order as values
    pose_quality: float | None      # calibrated quality if available
    view_quality: float | None

@dataclass(frozen=True)
class RepEvent:
    physical_rep_id: str            # unique in session; suppress duplicates
    start_s: float | None           # None if start was not reliably found
    end_s: float                    # causal completion event time
    arm: Arm
    count: int                      # count after this event for relevant arm/exercise
    segmentation_quality: float | None
    partial_status: Literal["yes", "no", "unknown"]
    has_reliable_interval: bool     # independent from completion detection

@dataclass(frozen=True)
class FormAssessment:
    physical_rep_id: str
    supported_error_ids: tuple[str, ...]
    probabilities: Mapping[str, float | None]
    thresholds: Mapping[str, float] # versioned, tuned on validation subjects only
    decisions: Mapping[str, TriState]
    abstention_reason: str | None   # e.g. unsupported_view or invalid_rep_segment

@dataclass(frozen=True)
class Feedback:
    physical_rep_id: str
    reviewed_cue_id: str            # approved cue text lives in a separate catalog
    body_region: str
    cooldown_until_s: float         # suppress repeated cues until this time

@dataclass(frozen=True)
class ModelManifest:
    model_version: str
    feature_schema_version: str
    feature_order: tuple[str, ...]
    missing_value_policy: str
    preprocessing_version: str
    exercise: Exercise
    variant: str
    supported_views: tuple[View, ...]
    training_provenance: str
    rights_scope: str
    sha256: str                    # artifact hash checked before load
```

The training annotation uses `observed|absent|unknown`; runtime decisions use `present|absent|unknown`. Mapping between them requires a validated, versioned model and view-specific label contract. `None` in an observation is not numerical zero. A mask entry may be true only for a finite, usable measurement; feature order and units must match the manifest exactly. Pose quality must include landmark visibility/in-frame checks relevant to that feature. The model manifest also needs extraction settings, pose-model version/hash, camera coordinate convention, temporal smoothing policy and approved error taxonomy version before deployment; the type above lists minimum fields rather than a final serializer.

**Completion is not segmentation.** A tracker may detect a plausible end event with no reliable start. Such an event can increment a research count if evaluated, but it must set `has_reliable_interval=False`; any form model that needs the whole rep must abstain. A partial movement can be a counted rep when independently defined without implying correct form. No feedback is emitted for unsupported error/view pairs, low quality, unknown assessment, invalid segment, uncalibrated probability or unapproved cue.

## State and reset policy

- Exercise, variant or declared view change creates a new session segment: close the active tracker without counting it, reset pose VIDEO-mode instance, temporal features, smoother, decoder and feedback cooldown as appropriate. Preserve completed counts only if the user explicitly wants a session-level total, keyed by exercise and arm.
- A non-increasing timestamp is an input error; a long timestamp gap or lost relevant landmarks invalidates any active incomplete rep and clears velocity/smoothing and causal model state. The gap threshold must be a versioned setting chosen on development recordings, not inferred from the future.
- Recorded replay starts each video with fresh pose and temporal state. Different camera views of one physical rep share an annotation ID but are never separate supervised repetitions. The display may mirror without swapping anatomical identities or changing values.
- Activity outside independently reviewed exercise/idle/transition intervals remains `unknown`. Unknown is never a verified idle negative, nor evidence that a detected event was false.

## Replay acceptance tests before any Phase 8C integration

1. Feed an identical saved **observation** sequence to offline and live adapters with frozen settings; assert identical ordered events, counts, abstentions and cue IDs. Frame-level pose outputs may differ across hardware; compare saved observations to isolate runtime determinism.
2. Reject a model if `feature_order`, units, schema version, missing masks, pose model or artifact hash disagree with its manifest. Verify all observed `valid=True` values are finite.
3. Replay irregular timestamps, tracking gaps, view changes, simultaneous left/right curl events and duplicate event candidates. Decoder output must remain causal, timestamp ordered and duplicate-free.
4. Replay independently annotated idle, transition and unknown intervals. Score false idle events only on verified idle; never cast unknown to negative.
5. Replay unsupported views and low-visibility frames. Assert form assessment abstains, gives a reason and emits no cue. A completed event without reliable start must abstain from whole-rep form classification.
6. Run legacy webcam control tests and a manual I/S/M/R/Q check after integration. The current preview and curl tracking remain unchanged in Phase 8A.
