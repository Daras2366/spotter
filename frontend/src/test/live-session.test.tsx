import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { LiveSessionPage, SessionSummary } from "@/components/spotter/live-session-real";

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("live session camera boundary", () => {
  it("renders the ended session with actual counts and missing assessments", () => {
    render(
      <SessionSummary
        record={{
          id: "one",
          startedAt: "2026-01-01T00:00:00Z",
          elapsedMs: 65000,
          repetitions: 1,
          partialAttempts: 2,
          trackingGaps: 3,
          windows: [],
          reps: [
            {
              repId: 1,
              timestampMs: 1000,
              durationMs: null,
              depth: { status: "detected", reason: null },
              back: { status: "not_detected", reason: null },
              heel: { status: "unable_to_assess", reason: "feet outside frame" },
            },
          ],
        }}
      />,
    );
    expect(screen.getByText(/1 completed reps/)).toHaveTextContent("2 partial attempts");
    expect(screen.getByText(/1 completed reps/)).toHaveTextContent("3 tracking gaps");
    expect(screen.getByText(/Depth: Issue detected/)).toHaveTextContent("Heels: Unable to assess");
    expect(screen.queryByText(/confidence/i)).not.toBeInTheDocument();
  });
  it("mirrors the video and skeleton coordinate layer together", () => {
    render(<LiveSessionPage />);
    const layer = screen.getByTestId("preview-coordinate-layer");
    expect(layer).toHaveClass("scale-x-[-1]");
    expect(layer).toContainElement(screen.getByLabelText("Live camera preview"));
    fireEvent.click(screen.getByLabelText("Mirror preview"));
    expect(layer).not.toHaveClass("scale-x-[-1]");
  });
  it("does not request camera access until Start session is pressed", async () => {
    const getUserMedia = vi.fn().mockRejectedValue(new Error("Permission denied"));
    vi.stubGlobal("navigator", {
      ...navigator,
      mediaDevices: { getUserMedia, enumerateDevices: vi.fn().mockResolvedValue([]) },
    });
    render(<LiveSessionPage />);
    expect(getUserMedia).not.toHaveBeenCalled();
    expect(
      screen.getByText("Camera is off. Start a session to request access."),
    ).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /start session/i }));
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("Permission denied"));
    expect(getUserMedia).toHaveBeenCalledTimes(1);
  });
});
