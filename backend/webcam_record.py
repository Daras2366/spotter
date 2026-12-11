"""Record an unmirrored, overlay-free camera clip for the squat benchmark."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import time

import cv2

MANIFEST_FIELDS = (
    "participant_id", "session_id", "recording_id", "scenario", "view", "camera_index",
    "width", "height", "reported_fps", "measured_fps", "frame_count", "video_sha256",
    "video_path", "timestamps_path", "capture_metadata_path", "annotation_path", "split",
)
ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
SCENARIOS = ("normal", "shallow", "mixed_depth", "heel_lift", "slow", "fast", "paused",
             "cropped", "front_facing", "non_squat")
WINDOW = "Spotter benchmark recorder"
COUNTDOWN_SECONDS = 5.0


class RecordingCancelled(Exception):
    """The user closed the preview without recording."""


def audible_cue(start: bool) -> None:
    """Use the native Windows speaker; fall back to a terminal bell elsewhere."""
    try:
        import winsound
        winsound.Beep(880 if start else 520, 180)
    except (ImportError, RuntimeError, OSError):
        print("\a", end="", flush=True)


def preview_frame(frame, lines: tuple[str, ...], *, recording: bool = False):
    """Draw only on the mirrored display copy, never on a camera frame."""
    display = cv2.flip(frame, 1)
    if recording:
        cv2.circle(display, (display.shape[1] - 26, 27), 11, (0, 0, 255), -1, cv2.LINE_AA)
    for index, line in enumerate(lines):
        cv2.putText(display, line, (18, 38 + index * 34), cv2.FONT_HERSHEY_SIMPLEX,
                    .8, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(display, line, (18, 38 + index * 34), cv2.FONT_HERSHEY_SIMPLEX,
                    .8, (30, 30, 30), 1, cv2.LINE_AA)
    return display


def await_start(camera, width: int, height: int) -> None:
    """Let the participant position themselves, then count down after Space."""
    countdown_start = None
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    print("Position yourself in the mirrored preview. Space: 5-second countdown; Q: cancel.", flush=True)
    while True:
        ok, frame = camera.read()
        tick = time.perf_counter()
        if not ok:
            raise RuntimeError("Camera read failed during preview")
        if frame.shape[:2] != (height, width):
            raise RuntimeError("Camera changed resolution during preview")
        if countdown_start is None:
            lines = ("READY  -  SPACE to start", "Q to cancel")
        else:
            remaining = COUNTDOWN_SECONDS - (tick - countdown_start)
            if remaining <= 0:
                return
            lines = (f"Recording starts in {math.ceil(remaining)}", "Q to cancel")
        cv2.imshow(WINDOW, preview_frame(frame, lines))
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q")):
            raise RecordingCancelled("Canceled before recording")
        if key == ord(" ") and countdown_start is None:
            countdown_start = tick


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def append_manifest(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if tuple(reader.fieldnames or ()) != MANIFEST_FIELDS:
                raise ValueError("Benchmark manifest header does not match the template")
            if any(old["recording_id"] == row["recording_id"] for old in reader):
                raise ValueError(f"Recording ID already exists in manifest: {row['recording_id']}")
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def existing_participant_split(path: Path, participant_id: str,
                               session_id: str, recording_id: str) -> str:
    if not path.exists():
        return "unassigned"
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != MANIFEST_FIELDS:
            raise ValueError("Benchmark manifest header does not match the template")
        rows = list(reader)
    if any(row["recording_id"] == recording_id for row in rows):
        raise ValueError("Recording ID already exists in manifest")
    if any(row["session_id"] == session_id and row["participant_id"] != participant_id for row in rows):
        raise ValueError("A session ID cannot refer to more than one participant")
    if any(row["split"] not in {"unassigned", "train", "validation", "test"} for row in rows):
        raise ValueError("Split must be unassigned, train, validation, or test")
    splits = {row["split"] for row in rows if row["participant_id"] == participant_id
              and row["split"] != "unassigned"}
    if len(splits) > 1:
        raise ValueError("Participant appears in multiple benchmark splits")
    return next(iter(splits), "unassigned")


def record(*, camera_index: int, seconds: float, output: Path, manifest: Path,
           participant_id: str, session_id: str, recording_id: str,
           scenario: str, view: str, backend: str = "msmf", headless: bool = False) -> dict:
    if not all(ID_PATTERN.fullmatch(value) for value in (participant_id, session_id, recording_id)):
        raise ValueError("IDs must use only letters, digits, underscores, and hyphens")
    if scenario not in SCENARIOS or view not in ("side_left", "side_right", "front", "other"):
        raise ValueError("Unknown scenario or view")
    if camera_index < 0 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Camera index and recording duration must be valid")
    if output.suffix.lower() != ".avi":
        raise ValueError("Use an .avi output path for the MJPEG camera recording")
    timestamps = output.with_suffix(".timestamps.csv")
    metadata_path = output.with_suffix(".capture.json")
    annotation_path = output.parent.parent / "annotations" / f"{recording_id}.csv"
    if any(path.exists() for path in (output, timestamps, metadata_path)):
        raise FileExistsError("Recording or sidecar already exists; choose a new recording ID")
    inherited_split = existing_participant_split(manifest, participant_id, session_id, recording_id)
    output.parent.mkdir(parents=True, exist_ok=True)
    capture_backend = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "auto": cv2.CAP_ANY}[backend]
    camera = cv2.VideoCapture(camera_index, capture_backend)
    writer = None
    window_open = False
    frame_times: list[int] = []
    stop_reason = "duration"
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Camera {camera_index} could not be opened")
        # No width, height, FPS, mirror, or image processing settings are applied.
        width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
        reported_fps = float(camera.get(cv2.CAP_PROP_FPS))
        if width <= 0 or height <= 0 or not math.isfinite(reported_fps) or reported_fps <= 0:
            raise RuntimeError("Camera did not report a usable native size and FPS")
        fourcc = int(camera.get(cv2.CAP_PROP_FOURCC))
        source_fourcc = "".join(chr((fourcc >> (8 * index)) & 255) for index in range(4))
        if not headless:
            window_open = True
            await_start(camera, width, height)
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"MJPG"), reported_fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError("Could not open MJPEG video writer")
        print(f"Recording camera {camera_index}: {width}x{height} at reported {reported_fps:.2f} FPS; "
              f"{'Ctrl+C' if headless else 'Q'} stops early.", flush=True)
        audible_cue(True)
        began = time.perf_counter()
        while True:
            ok, frame = camera.read()
            tick = time.perf_counter()
            if not ok:
                raise RuntimeError("Camera read failed")
            if frame.shape[:2] != (height, width):
                raise RuntimeError("Camera changed resolution during recording")
            timestamp = max(round((tick - began) * 1000), frame_times[-1] + 1 if frame_times else 0)
            writer.write(frame)  # Original camera orientation and pixels; no UI or pose overlay.
            frame_times.append(timestamp)
            if not headless:
                elapsed = tick - began
                remaining = max(0.0, seconds - elapsed)
                cv2.imshow(WINDOW, preview_frame(frame, ("REC", f"Elapsed {elapsed:.1f}s",
                                                       f"Remaining {remaining:.1f}s", "Q to finish"),
                                                     recording=True))
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                    stop_reason = "q"
                    break
            if tick - began >= seconds:
                break
        audible_cue(False)
    except KeyboardInterrupt:
        if not frame_times:
            if writer is not None:
                writer.release()
                writer = None
            if output.exists():
                output.unlink()
            raise RuntimeError("Recording stopped before the first frame") from None
        stop_reason = "interrupt"
        audible_cue(False)
    except Exception:
        if writer is not None:
            writer.release()
            writer = None
        if output.exists():
            output.unlink()  # This invocation created the file; discard an incomplete clip.
        raise
    finally:
        if writer is not None:
            writer.release()
        camera.release()
        if window_open:
            cv2.destroyWindow(WINDOW)
    with timestamps.open("w", newline="", encoding="utf-8") as stream:
        csv_writer = csv.writer(stream)
        csv_writer.writerow(("frame_index", "timestamp_ms"))
        csv_writer.writerows(enumerate(frame_times))
    intervals = [later - earlier for earlier, later in zip(frame_times, frame_times[1:])]
    measured_fps = 1000 * (len(frame_times) - 1) / (frame_times[-1] - frame_times[0]) if len(frame_times) > 1 else None
    report = {"participant_id": participant_id, "session_id": session_id, "recording_id": recording_id,
              "scenario": scenario, "view": view, "camera_index": camera_index, "camera_backend": backend,
              "width": width, "height": height, "reported_fps": reported_fps,
              "source_fourcc": source_fourcc, "container": "AVI", "video_codec": "MJPG",
              "frame_count": len(frame_times), "duration_ms": frame_times[-1] - frame_times[0],
              "stop_reason": stop_reason, "capture_mode": "headless" if headless else "preview",
              "preview_mirrored": not headless, "countdown_seconds": 0 if headless else COUNTDOWN_SECONDS,
              "measured_fps": measured_fps, "median_frame_interval_ms": statistics.median(intervals) if intervals else None,
              "video_sha256": file_sha256(output), "video_path": str(output),
              "timestamps_path": str(timestamps),
              "note": "Unmirrored, no overlay or resize in saved video. Preview alone is mirrored. MJPEG encodes the original camera frames; timestamps are measured after each read."}
    metadata_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    append_manifest(manifest, {key: report.get(key, "") for key in MANIFEST_FIELDS}
                    | {"capture_metadata_path": str(metadata_path), "annotation_path": str(annotation_path),
                       "split": inherited_split})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--backend", choices=("dshow", "msmf", "auto"), default="msmf")
    parser.add_argument("--headless", action="store_true", help="record immediately without opening a preview")
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--participant-id", required=True)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--recording-id", required=True)
    parser.add_argument("--scenario", choices=SCENARIOS, required=True)
    parser.add_argument("--view", choices=("side_left", "side_right", "front", "other"), required=True)
    args = parser.parse_args()
    try:
        result = record(camera_index=args.camera, seconds=args.seconds, output=args.output, manifest=args.manifest,
                        participant_id=args.participant_id, session_id=args.session_id, recording_id=args.recording_id,
                        scenario=args.scenario, view=args.view, backend=args.backend, headless=args.headless)
    except RecordingCancelled as exc:
        print(str(exc))
    else:
        print(json.dumps(result, indent=2))
