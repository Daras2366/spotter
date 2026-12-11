import { describe, expect, it } from "vitest";

import { demoWorkoutSnapshot, mockSessions } from "@/data/mock-data";
import { SUPPORTED_EXERCISES } from "@/types/spotter";

describe("Spotter demo data boundaries", () => {
  it("keeps the MVP limited to bodyweight squats", () => {
    expect(SUPPORTED_EXERCISES).toEqual(["Bodyweight squats"]);
    expect(mockSessions.every((session) => session.exercise === "Bodyweight squats")).toBe(true);
  });

  it("marks every sample session and live preview as demonstration data", () => {
    expect(mockSessions.every((session) => session.isDemo)).toBe(true);
    expect(demoWorkoutSnapshot.source).toBe("demo");
  });
});
