import { describe, expect, it, vi } from "vitest";
import { SessionRecorder, loadSessions, saveSession } from "@/lib/session-record";
import { VoiceFeedback } from "@/lib/voice-feedback";
import type { LiveDetectorResult, SquatInferenceResult } from "@/types/spotter";

const detector = (
  label: LiveDetectorResult["label"],
  window_id: number | null = 1,
): LiveDetectorResult => ({
  state: label ? "prediction" : "unavailable",
  label,
  reason: label ? null : "feet outside frame",
  score: null,
  score_description: null,
  source: "test",
  model: "test",
  observation_unit: "movement_window",
  rep_id: null,
  window_id,
});
const frame = (overrides: Partial<SquatInferenceResult> = {}): SquatInferenceResult => ({
  type: "result",
  session_id: "s",
  frame_id: "1",
  timestamp_ms: 100,
  processing_ms: 2,
  frame_width: 640,
  frame_height: 480,
  pose_detected: true,
  tracking_status: "tracking",
  view_status: "SIDE_LEFT",
  position_hint: "",
  landmarks: [],
  repetitions: 0,
  partial_attempts: 0,
  phase: "DESCENDING",
  detectors: {
    depth: detector(null, null),
    back: detector("source_error_detected"),
    heel: detector(null),
  },
  completed_rep: null,
  latest_completed_rep: null,
  ...overrides,
});

describe("live session records", () => {
  it("counts a stable window once and attributes it to its completed rep", () => {
    const recorder = new SessionRecorder("s", "2026-01-01T00:00:00Z", 1000);
    for (let i = 0; i < 8; i++) recorder.add(frame());
    recorder.add(
      frame({
        repetitions: 1,
        completed_rep: {
          rep_id: 1,
          timestamp_ms: 500,
          duration_ms: 400,
          pose_samples: 10,
          depth: {
            ...detector("source_depth_criterion_met", null),
            observation_unit: "completed_repetition",
            rep_id: 1,
          },
        },
      }),
    );
    const report = recorder.finish(3100);
    expect(report.elapsedMs).toBe(2100);
    expect(report.reps).toHaveLength(1);
    expect(report.windows).toHaveLength(1);
    expect(report.windows[0]!.repId).toBe(1);
    expect(report.reps[0]!.back.status).toBe("detected");
    expect(report.reps[0]!.heel.status).toBe("unable_to_assess");
    expect(report.reps[0]!.depth.status).toBe("not_detected");
  });

  it("keeps missing evidence, tracking gaps, partial attempts, and local records", () => {
    localStorage.clear();
    const recorder = new SessionRecorder("s2", "2026-01-01T00:00:00Z", 0);
    recorder.add(frame({ pose_detected: false, partial_attempts: 1 }));
    recorder.add(frame({ pose_detected: false, partial_attempts: 1 }));
    recorder.add(frame({ pose_detected: true, partial_attempts: 1 }));
    recorder.add(frame({ pose_detected: false, partial_attempts: 2 }));
    const report = recorder.finish(500);
    expect(report.trackingGaps).toBe(2);
    expect(report.partialAttempts).toBe(2);
    expect(saveSession(report)).toBe(true);
    expect(loadSessions()).toEqual([report]);
  });

  it("does not turn repeated standing feedback into a stable mistake", () => {
    const recorder = new SessionRecorder("s3", "2026-01-01T00:00:00Z", 0);
    recorder.add(frame());
    const held = detector("source_error_detected");
    held.reason = "last moving pose";
    for (let i = 0; i < 5; i++)
      recorder.add(
        frame({
          phase: "STANDING",
          detectors: {
            depth: detector(null, null),
            back: held,
            heel: detector(null),
          },
        }),
      );
    expect(recorder.finish(500).windows[0]!.back.status).toBe("unable_to_assess");
  });

  it("deduplicates speech, respects overlap and cooldown, and clears on reset", () => {
    const speak = vi.fn();
    const cancel = vi.fn();
    const voice = new VoiceFeedback(
      { speak, cancel },
      (text) => ({ text }) as SpeechSynthesisUtterance,
      5000,
    );
    for (let i = 0; i < 8; i++) voice.accept(frame(), 1000 + i * 100, false);
    expect(speak).toHaveBeenCalledTimes(1);
    voice.accept(
      frame({
        detectors: {
          depth: detector(null, null),
          back: detector(null),
          heel: detector("source_error_detected", 2),
        },
      }),
      8000,
      false,
    );
    expect(speak).toHaveBeenCalledTimes(1);
    voice.reset();
    expect(cancel).toHaveBeenCalled();
    for (let i = 0; i < 3; i++) voice.accept(frame(), 9000 + i * 100, false);
    expect(speak).toHaveBeenCalledTimes(2);
  });
});
