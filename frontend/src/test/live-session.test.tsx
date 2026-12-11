import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { LiveSessionPage } from "@/components/spotter/live-session-real";

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("live session camera boundary", () => {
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
