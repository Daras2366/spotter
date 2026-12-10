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