import type { LiveWorkoutSnapshot, WeeklyActivityDay, WorkoutSession } from "@/types/spotter";

export const demoWorkoutSnapshot: LiveWorkoutSnapshot = {
  source: "demo",
  repCount: 8,
  movementPhase: "Ascending",
  poseQuality: { label: "Good", score: 89 },
  lastRepFeedback: {
    issue: "Heel Lift",
    result: "Likely",
    confidence: 72,
    explanation:
      "A small heel lift may be visible as you rise. This is an experimental observation, not coaching advice.",
  },
  unableToAssessReason:
    "This demo view includes an example where movement cannot be assessed clearly because visibility is limited.",
};

export const weeklyActivity: WeeklyActivityDay[] = [
  { day: "Mon", repetitions: 12 },
  { day: "Tue", repetitions: 18 },
  { day: "Wed", repetitions: 9 },
  { day: "Thu", repetitions: 24 },
  { day: "Fri", repetitions: 14 },
  { day: "Sat", repetitions: 20 },
  { day: "Sun", repetitions: 0 },
];

export const mockSessions: WorkoutSession[] = [
  {
    id: "session-1",
    dateLabel: "Today",
    startTime: "9:42 AM",
    durationMinutes: 12,
    exercise: "Bodyweight squats",
    repetitions: 18,
    quality: "Strong",
    summary: "A steady practice session with consistent depth in the example summary.",
    isDemo: true,
  },
  {
    id: "session-2",
    dateLabel: "Dec 8, 2026",
    startTime: "6:20 PM",
    durationMinutes: 10,
    exercise: "Bodyweight squats",
    repetitions: 16,
    quality: "Steady",
    summary: "A relaxed set with a comfortable pace across the demonstration session.",
    isDemo: true,
  },
  {
    id: "session-3",
    dateLabel: "Dec 6, 2026",
    startTime: "8:05 AM",
    durationMinutes: 14,
    exercise: "Bodyweight squats",
    repetitions: 22,
    quality: "Strong",
    summary: "The sample summary shows a longer set with a consistent rhythm.",
    isDemo: true,
  },
  {
    id: "session-4",
    dateLabel: "Dec 4, 2026",
    startTime: "5:34 PM",
    durationMinutes: 8,
    exercise: "Bodyweight squats",
    repetitions: 11,
    quality: "Needs review",
    summary: "This sample session includes more moments with unclear visibility.",
    isDemo: true,
  },
];
