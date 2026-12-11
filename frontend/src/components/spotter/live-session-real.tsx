import { Camera, CircleAlert, Play, RotateCcw, Square } from "lucide-react";
import { useSquatSession } from "@/hooks/use-squat-session";
import type {
  LiveDetectorResult,
  LiveLandmark,
  SquatInferenceResult,
  RecordedSession,
  RecordedAssessment,
} from "@/types/spotter";

const EDGES = [
  [11, 12],
  [11, 23],
  [12, 24],
  [23, 24],
  [23, 25],
  [25, 27],
  [27, 29],
  [29, 31],
  [24, 26],
  [26, 28],
  [28, 30],
  [30, 32],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
] as const;

function visible(point: LiveLandmark | undefined): point is LiveLandmark {
  return (
    !!point &&
    Number.isFinite(point.x) &&
    Number.isFinite(point.y) &&
    (point.visibility ?? 0) >= 0.5
  );
}

function Skeleton({ result }: { result: SquatInferenceResult | null }) {
  if (!result?.pose_detected || result.landmarks.length !== 33) return null;
  const points = result.landmarks;
  const width = result.frame_width;
  const height = result.frame_height;
  return (
    <svg
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 size-full object-contain"
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="xMidYMid meet"
    >
      {EDGES.map(
        ([a, b]) =>
          visible(points[a]) &&
          visible(points[b]) && (
            <line
              key={`${a}-${b}`}
              x1={points[a].x * width}
              y1={points[a].y * height}
              x2={points[b].x * width}
              y2={points[b].y * height}
              stroke="#99f6e4"
              strokeWidth={Math.max(2, width / 170)}
              strokeLinecap="round"
            />
          ),
      )}
      {points.map(
        (point, index) =>
          visible(point) && (
            <circle
              key={index}
              cx={point.x * width}
              cy={point.y * height}
              r={Math.max(2, width / 130)}
              fill="#ffcf9f"
              stroke="#104e49"
              strokeWidth="1"
            />
          ),
      )}
    </svg>
  );
}

function DetectorCard({
  title,
  detector,
}: {
  title: string;
  detector: LiveDetectorResult | undefined;
}) {
  const predicted = detector?.state === "prediction";
  const headline = !detector
    ? "Waiting for session"
    : detector.state === "unsupported_view"
      ? "Side view needed"
      : detector.state === "unavailable"
        ? "Unable to assess"
        : detector.state === "observing"
          ? "Observing movement"
          : detector.state === "waiting"
            ? "Waiting for movement"
            : detector.label === "source_error_detected"
              ? title === "Squat depth"
                ? "Depth may be too shallow"
                : title === "Heel lift"
                  ? "Heel lift detected"
                  : "Back posture issue detected"
              : detector.label === "source_error_not_detected"
                ? "No issue detected"
                : detector.label === "source_depth_criterion_failed"
                  ? "Depth may be too shallow"
                  : "Depth target met";
  return (
    <div className="rounded-[20px] border border-border bg-card p-4" aria-live="polite">
      <p className="text-xs font-semibold text-muted-foreground">{title}</p>
      <p className={`mt-2 text-sm font-bold ${predicted ? "text-deep-teal" : "text-foreground"}`}>
        {headline}
      </p>
      {(detector?.state === "unavailable" || detector?.state === "unsupported_view") && (
        <p className="mt-1 text-xs text-muted-foreground">
          {detector.reason?.includes("feet")
            ? "Keep your feet in frame."
            : detector.reason?.includes("side view") || detector.state === "unsupported_view"
              ? "Turn side-on to the camera."
              : "More clear movement is needed."}
        </p>
      )}
      {predicted && (
        <p className="mt-2 text-[11px] text-muted-foreground">
          {detector.observation_unit === "completed_repetition"
            ? `Completed rep #${detector.rep_id}`
            : `Movement window #${detector.window_id}`}
        </p>
      )}
    </div>
  );
}

const stateText: Record<string, string> = {
  idle: "Ready to start",
  requesting_camera: "Requesting camera permission",
  connecting: "Connecting to local backend",
  backend_unavailable: "Backend unavailable",
  loading_models: "Loading frozen models",
  waiting_for_position: "Waiting for clear side view",
  tracking: "Tracking squat",
  tracking_lost: "Tracking lost",
  ending: "Ending session",
  error: "Session error",
};

export function LiveSessionPage() {
  const session = useSquatSession();
  const { result, state } = session;
  const active = session.active;
  return (
    <div className="space-y-5">
      <div>
        <p className="text-[10px] font-bold uppercase tracking-[0.18em] text-primary">
          Live session · local webcam
        </p>
        <h2 className="mt-1 text-[26px] font-bold tracking-tight text-foreground sm:text-[30px]">
          Bodyweight squat practice
        </h2>
        <p className="mt-1 text-sm text-muted-foreground">
          Side view, either direction. Keep your whole body and feet in frame.
        </p>
      </div>
      <section className="rounded-[26px] border border-border/75 bg-card p-4 spotter-card-shadow sm:p-6">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <p className="text-sm font-bold text-foreground">Camera and pose tracking</p>
          <span
            role="status"
            className="rounded-full bg-mint px-3 py-1.5 text-xs font-semibold text-deep-teal"
          >
            {stateText[state]}
          </span>
        </div>
        <div className="grid gap-5 xl:grid-cols-[minmax(0,1.45fr)_minmax(280px,0.75fr)]">
          <div>
            <div className="relative flex aspect-[4/3] items-center justify-center overflow-hidden rounded-[22px] bg-deep-teal text-center text-white">
              <div
                data-testid="preview-coordinate-layer"
                className={`absolute inset-0 ${session.mirrored ? "scale-x-[-1]" : ""}`}
              >
                <video
                  ref={session.videoRef}
                  autoPlay
                  muted
                  playsInline
                  aria-label="Live camera preview"
                  className={`absolute inset-0 size-full object-contain ${active ? "" : "invisible"}`}
                />
                {active && <Skeleton result={result} />}
              </div>
              {!active && (
                <p className="relative px-6 text-sm">
                  Camera is off. Start a session to request access.
                </p>
              )}
            </div>
            <div className="mt-3 flex flex-wrap gap-4 text-xs text-muted-foreground">
              <label>
                <input
                  type="checkbox"
                  checked={session.mirrored}
                  onChange={(event) => session.setMirrored(event.target.checked)}
                />{" "}
                Mirror preview
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={session.voiceEnabled}
                  onChange={(event) => session.setVoiceEnabled(event.target.checked)}
                />{" "}
                Voice feedback
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={session.announceReps}
                  onChange={(event) => session.setAnnounceReps(event.target.checked)}
                  disabled={!session.voiceEnabled}
                />{" "}
                Announce reps
              </label>
            </div>
            <p className="mt-2 text-xs text-muted-foreground" aria-live="polite">
              {result?.position_hint ?? "Stand side-on, with hips, knees and feet visible."}
            </p>
            {session.error && (
              <p role="alert" className="mt-2 rounded-xl bg-peach p-3 text-xs text-foreground">
                {session.error}
              </p>
            )}
            <div className="mt-4 flex flex-wrap gap-2">
              {!active ? (
                <button
                  type="button"
                  onClick={session.start}
                  disabled={
                    state === "requesting_camera" ||
                    state === "connecting" ||
                    state === "loading_models"
                  }
                  className="inline-flex min-h-11 items-center gap-2 rounded-2xl bg-primary px-5 text-sm font-bold text-primary-foreground disabled:opacity-60"
                >
                  <Play className="size-4" /> Start session
                </button>
              ) : (
                <>
                  <button
                    type="button"
                    onClick={session.reset}
                    disabled={
                      state !== "tracking" &&
                      state !== "tracking_lost" &&
                      state !== "waiting_for_position"
                    }
                    className="inline-flex min-h-11 items-center gap-2 rounded-2xl border border-border px-4 text-sm font-bold text-foreground disabled:opacity-60"
                  >
                    <RotateCcw className="size-4" /> Reset counts
                  </button>
                  <button
                    type="button"
                    onClick={session.stop}
                    className="inline-flex min-h-11 items-center gap-2 rounded-2xl bg-coral px-4 text-sm font-bold text-primary-foreground"
                  >
                    <Square className="size-4" /> End session
                  </button>
                </>
              )}
              {!active && session.cameras.length > 1 && (
                <label className="flex items-center gap-2 text-xs text-muted-foreground">
                  <Camera className="size-4" /> Camera
                  <select
                    aria-label="Camera"
                    value={session.cameraId}
                    onChange={(event) => session.setCameraId(event.target.value)}
                    className="rounded-lg border border-border bg-card p-2 text-foreground"
                  >
                    <option value="">Default</option>
                    {session.cameras.map((camera) => (
                      <option key={camera.deviceId} value={camera.deviceId}>
                        {camera.label || camera.deviceId}
                      </option>
                    ))}
                  </select>
                </label>
              )}
            </div>
          </div>
          <div className="space-y-3">
            <div className="rounded-[22px] bg-deep-teal p-5 text-primary-foreground">
              <p className="text-xs font-semibold opacity-75">COMPLETED REPS</p>
              <p className="mt-2 text-6xl font-bold tabular-nums">
                {String(result?.repetitions ?? 0).padStart(2, "0")}
              </p>
              <p className="mt-2 text-xs opacity-75">
                Partial attempts: {result?.partial_attempts ?? 0}
              </p>
            </div>
            <div className="space-y-3">
              <DetectorCard title="Squat depth" detector={result?.detectors.depth} />
              <DetectorCard title="Back posture" detector={result?.detectors.back} />
              <DetectorCard title="Heel lift" detector={result?.detectors.heel} />
            </div>
            <details className="rounded-[18px] border border-border p-4 text-xs text-muted-foreground">
              <summary className="cursor-pointer font-bold text-foreground">Diagnostics</summary>
              <div className="mt-3 grid grid-cols-2 gap-3">
                <div className="rounded-[18px] bg-mint/80 p-4">
                  <p className="text-xs text-muted-foreground">Movement phase</p>
                  <p className="mt-1 text-sm font-bold">{result?.phase ?? "Waiting"}</p>
                </div>
                <div className="rounded-[18px] bg-butter/80 p-4">
                  <p className="text-xs text-muted-foreground">Tracking</p>
                  <p className="mt-1 text-sm font-bold">{result?.tracking_status ?? "Waiting"}</p>
                </div>
              </div>
              <div className="mt-3 text-xs text-muted-foreground">
                <p>
                  Elapsed: {Math.floor(session.elapsedSeconds / 60)}:
                  {String(session.elapsedSeconds % 60).padStart(2, "0")}
                </p>
                <p>
                  Analysis: {session.inferenceFps.toFixed(1)} FPS · last response{" "}
                  {session.responseLatencyMs ?? "—"} ms
                </p>
                <p>
                  Missed target slots: {session.skippedFrames} · target {session.targetFps} FPS
                </p>
                {result?.latest_completed_rep && (
                  <p className="mt-2">
                    Latest completed rep: #{result.latest_completed_rep.rep_id} ·{" "}
                    {result.latest_completed_rep.pose_samples} tracked poses ·{" "}
                    {result.latest_completed_rep.duration_ms ?? "—"} ms
                  </p>
                )}
                {result &&
                  Object.entries(result.detectors).map(([name, detector]) => (
                    <p key={name} className="mt-1">
                      {name}: {detector.source} · {detector.model} · uncalibrated score{" "}
                      {detector.score?.toFixed(2) ?? "—"}
                    </p>
                  ))}
              </div>
            </details>
          </div>
        </div>
      </section>
      {session.summary && (
        <SessionSummary record={session.summary} saveFailed={session.saveFailed} />
      )}
      <p className="flex items-start gap-2 rounded-[18px] border border-border bg-card p-4 text-xs leading-relaxed text-muted-foreground">
        <CircleAlert className="mt-0.5 size-4 shrink-0 text-coral" />
        Form feedback is experimental and may be inaccurate on a webcam. It is based on research
        recordings and is not a diagnosis or coaching guarantee. Heel feedback needs a clear view of
        your feet. Dashboard examples remain demo data; real sessions appear separately in History.
      </p>
    </div>
  );
}

function assessmentText(value: RecordedAssessment): string {
  return value.status === "detected"
    ? "Issue detected"
    : value.status === "not_detected"
      ? "No issue detected"
      : "Unable to assess";
}

export function SessionSummary({
  record,
  saveFailed = false,
}: {
  record: RecordedSession;
  saveFailed?: boolean;
}) {
  const unmatched = record.windows.filter((window) => window.repId == null);
  const tally = (name: "depth" | "back" | "heel") => ({
    detected: record.reps.filter((rep) => rep[name].status === "detected").length,
    clear: record.reps.filter((rep) => rep[name].status === "not_detected").length,
    unable: record.reps.filter((rep) => rep[name].status === "unable_to_assess").length,
  });
  return (
    <section
      className="rounded-[22px] border border-border bg-card p-5"
      aria-label="Session summary"
    >
      <h3 className="text-lg font-bold">Session summary</h3>
      <p className="mt-2 text-sm">
        {record.repetitions} completed reps · {record.partialAttempts} partial attempts ·{" "}
        {Math.floor(record.elapsedMs / 60000)}:
        {String(Math.floor(record.elapsedMs / 1000) % 60).padStart(2, "0")} elapsed ·{" "}
        {record.trackingGaps} tracking gaps
      </p>
      {saveFailed && (
        <p role="alert" className="mt-2 text-sm">
          Local storage is unavailable; this summary was not saved.
        </p>
      )}
      {record.reps.length === 0 && <p className="mt-3 text-sm">No completed reps were recorded.</p>}
      {record.reps.length > 0 && (
        <div className="mt-3 grid gap-2 text-xs sm:grid-cols-3">
          {(["depth", "back", "heel"] as const).map((name) => {
            const counts = tally(name);
            return (
              <p key={name} className="rounded-xl bg-muted p-3">
                <strong className="capitalize">{name}</strong>
                <br />
                {counts.detected} issue detected · {counts.clear} no issue detected ·{" "}
                {counts.unable} unable to assess
              </p>
            );
          })}
        </div>
      )}
      {record.reps.map((rep) => (
        <div key={rep.repId} className="mt-3 rounded-xl bg-muted p-3 text-sm">
          <p className="font-bold">Rep #{rep.repId}</p>
          <p>
            Depth: {assessmentText(rep.depth)} · Back: {assessmentText(rep.back)} · Heels:{" "}
            {assessmentText(rep.heel)}
          </p>
        </div>
      ))}
      {unmatched.length > 0 && (
        <div className="mt-3 text-xs text-muted-foreground">
          <p>Movement windows outside completed reps: {unmatched.length}</p>
          {unmatched.map((window) => (
            <p key={window.windowId}>
              Window #{window.windowId}: Back {assessmentText(window.back).toLowerCase()}, heels{" "}
              {assessmentText(window.heel).toLowerCase()}
            </p>
          ))}
        </div>
      )}
    </section>
  );
}
