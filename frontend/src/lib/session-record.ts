import type {
  LiveDetectorResult,
  RecordedAssessment,
  RecordedSession,
  RecordedWindow,
  SquatInferenceResult,
} from "@/types/spotter";

export const STORAGE_KEY = "spotter.liveSessions.v1";
const unable = (reason: string | null = "Not enough usable evidence"): RecordedAssessment => ({
  status: "unable_to_assess",
  reason,
});

export function assessmentOf(value: LiveDetectorResult | null | undefined): RecordedAssessment {
  if (value?.state !== "prediction") return unable(value?.reason ?? null);
  if (value.label === "source_error_detected" || value.label === "source_depth_criterion_failed")
    return { status: "detected", reason: null };
  if (value.label === "source_error_not_detected" || value.label === "source_depth_criterion_met")
    return { status: "not_detected", reason: null };
  return unable(value.reason);
}

type WindowEvidence = RecordedWindow & {
  streak: Record<"back" | "heel", number>;
  last: Record<"back" | "heel", string>;
};

export class SessionRecorder {
  private reps = new Map<number, RecordedSession["reps"][number]>();
  private windows = new Map<number, WindowEvidence>();
  private gaps = 0;
  private inGap = false;
  private repetitions = 0;
  private partialAttempts = 0;
  constructor(
    readonly id: string,
    readonly startedAt: string,
    private startedMs: number,
  ) {}

  add(result: SquatInferenceResult) {
    this.repetitions = result.repetitions;
    this.partialAttempts = result.partial_attempts;
    const lost = !result.pose_detected;
    if (lost && !this.inGap) this.gaps++;
    this.inGap = lost;
    for (const name of ["back", "heel"] as const) {
      const detector = result.detectors[name];
      for (const previous of this.windows.values()) {
        if (previous.windowId !== detector.window_id) {
          previous.streak[name] = 0;
          previous.last[name] = "";
        }
      }
      if (detector.window_id == null) continue;
      let window = this.windows.get(detector.window_id);
      if (!window) {
        window = {
          windowId: detector.window_id,
          back: unable(),
          heel: unable(),
          repId: null,
          streak: { back: 0, heel: 0 },
          last: { back: "", heel: "" },
        };
        this.windows.set(detector.window_id, window);
      }
      if (detector.state !== "prediction" || detector.reason === "last moving pose") {
        window.streak[name] = 0;
        window.last[name] = "";
        continue;
      }
      const current = assessmentOf(detector);
      const key = current.status;
      window.streak[name] = window.last[name] === key ? window.streak[name] + 1 : 1;
      window.last[name] = key;
      if (
        window.streak[name] >= 3 &&
        (current.status === "detected" || window[name].status !== "detected")
      )
        window[name] = current;
    }
    const completed = result.completed_rep;
    if (completed && !this.reps.has(completed.rep_id)) {
      const windowId =
        completed.window_id ?? result.detectors.back.window_id ?? result.detectors.heel.window_id;
      const window = windowId == null ? undefined : this.windows.get(windowId);
      if (window) window.repId = completed.rep_id;
      this.reps.set(completed.rep_id, {
        repId: completed.rep_id,
        timestampMs: completed.timestamp_ms,
        durationMs: completed.duration_ms,
        depth: assessmentOf(completed.depth),
        back: window?.back ?? unable(),
        heel: window?.heel ?? unable(),
      });
    }
  }

  finish(nowMs: number): RecordedSession {
    // Refresh rep assessments from their completed movement windows.
    for (const window of this.windows.values()) {
      if (window.repId != null) {
        const rep = this.reps.get(window.repId);
        if (rep) {
          rep.back = window.back;
          rep.heel = window.heel;
        }
      }
    }
    return {
      id: this.id,
      startedAt: this.startedAt,
      elapsedMs: Math.max(0, nowMs - this.startedMs),
      repetitions: this.repetitions,
      partialAttempts: this.partialAttempts,
      trackingGaps: this.gaps,
      reps: [...this.reps.values()],
      windows: [...this.windows.values()].map(({ windowId, back, heel, repId }) => ({
        windowId,
        back,
        heel,
        repId,
      })),
    };
  }
}

export function loadSessions(): RecordedSession[] {
  try {
    const value: unknown = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "[]");
    return Array.isArray(value)
      ? value.filter(
          (item): item is RecordedSession =>
            !!item &&
            typeof item.id === "string" &&
            Array.isArray(item.reps) &&
            Array.isArray(item.windows),
        )
      : [];
  } catch {
    return [];
  }
}

export function saveSession(session: RecordedSession): boolean {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify([session, ...loadSessions()].slice(0, 100)));
    return true;
  } catch {
    return false;
  }
}
