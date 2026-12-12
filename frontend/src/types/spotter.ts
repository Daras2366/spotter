export const SUPPORTED_EXERCISES = ["Bodyweight squats"] as const;

export type SupportedExercise = (typeof SUPPORTED_EXERCISES)[number];
export type MovementPhase = "Descending" | "At the bottom" | "Ascending" | "Standing";
export type SessionQuality = "Strong" | "Steady" | "Needs review";

export interface PoseQuality {
  label: "Good" | "Fair" | "Unclear";
  score: number;
}

export interface FormFeedback {
  issue: "Heel Lift";
  result: "Likely" | "Unclear";
  confidence: number;
  explanation: string;
}

export interface LiveWorkoutSnapshot {
  source: "demo" | "live";
  repCount: number;
  movementPhase: MovementPhase;
  poseQuality: PoseQuality;
  lastRepFeedback: FormFeedback;
  unableToAssessReason: string;
}

export interface WorkoutSession {
  id: string;
  dateLabel: string;
  startTime: string;
  durationMinutes: number;
  exercise: SupportedExercise;
  repetitions: number;
  quality: SessionQuality;
  summary: string;
  isDemo: true;
}

export interface WeeklyActivityDay {
  day: string;
  repetitions: number;
}

export type LiveConnectionState =
  | "idle"
  | "requesting_camera"
  | "connecting"
  | "backend_unavailable"
  | "loading_models"
  | "waiting_for_position"
  | "tracking"
  | "tracking_lost"
  | "ending"
  | "error";

export interface LiveLandmark {
  x: number;
  y: number;
  z: number;
  visibility: number | null;
  presence: number | null;
}

export interface LiveDetectorResult {
  state: "waiting" | "observing" | "prediction" | "unavailable" | "unsupported_view";
  label:
    | "source_error_detected"
    | "source_error_not_detected"
    | "source_depth_criterion_failed"
    | "source_depth_criterion_met"
    | null;
  reason: string | null;
  score: number | null;
  score_description: string | null;
  source: string;
  model: string;
  observation_unit: "completed_repetition" | "movement_window";
  rep_id: number | null;
  window_id: number | null;
}

export interface LiveCompletedRep {
  rep_id: number;
  timestamp_ms: number;
  duration_ms: number | null;
  pose_samples: number;
  window_id?: number | null;
  depth: LiveDetectorResult;
}

export interface SquatInferenceResult {
  type: "result";
  session_id: string;
  frame_id: string;
  timestamp_ms: number;
  processing_ms: number;
  frame_width: number;
  frame_height: number;
  pose_detected: boolean;
  tracking_status: string;
  view_status: string;
  position_hint: string;
  landmarks: LiveLandmark[];
  repetitions: number;
  partial_attempts: number;
  phase: string;
  detectors: { depth: LiveDetectorResult; back: LiveDetectorResult; heel: LiveDetectorResult };
  completed_rep: LiveCompletedRep | null;
  latest_completed_rep: LiveCompletedRep | null;
}

export type AssessmentStatus = "detected" | "not_detected" | "unable_to_assess";
export interface RecordedAssessment {
  status: AssessmentStatus;
  reason: string | null;
}
export interface RecordedRep {
  repId: number;
  timestampMs: number;
  durationMs: number | null;
  depth: RecordedAssessment;
  back: RecordedAssessment;
  heel: RecordedAssessment;
}
export interface RecordedWindow {
  windowId: number;
  back: RecordedAssessment;
  heel: RecordedAssessment;
  repId: number | null;
}
export interface RecordedSession {
  id: string;
  startedAt: string;
  elapsedMs: number;
  repetitions: number;
  partialAttempts: number;
  trackingGaps: number;
  reps: RecordedRep[];
  windows: RecordedWindow[];
}
