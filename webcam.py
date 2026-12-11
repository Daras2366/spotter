"""Live pose preview. Frames stay in memory and are never saved or sent."""

import argparse
from collections import deque
from statistics import median
import time

import cv2
import mediapipe as mp

from spotter_ml.exercises.curl.features import ArmResult, CurlFeatureExtractor, CurlFrame, FeatureValues
from spotter_ml.core.pose_detector import PoseDetector, PoseFrame, is_visible, next_timestamp_ms, normalized_to_pixel
from spotter_ml.exercises.curl.tracker import (
    ArmProgress, CurlRepetitionTracker, RepetitionFrame, RepetitionResult,
    format_diagnostic,
)
from spotter_ml.core.capture_stream import CaptureStream
from spotter_ml.paths import POSE_LITE as MODEL_PATH


CONNECTIONS = mp.tasks.vision.PoseLandmarksConnections.POSE_LANDMARKS
VISIBILITY_THRESHOLD = 0.5


def display_point(point: tuple[int, int] | None, width: int, mirrored: bool) -> tuple[int, int] | None:
    """Map an original-frame pixel to its location in the preview."""
    if point is None:
        return None
    return (width - 1 - point[0], point[1]) if mirrored else point


def panel_sides(mirrored: bool) -> tuple[str, str]:
    """Order anatomical labels to match a front-facing person on screen."""
    return ("left", "right") if mirrored else ("right", "left")


def draw_pose(frame, pose: PoseFrame, mirrored: bool = False) -> int:
    height, width = frame.shape[:2]
    points = [
        display_point(normalized_to_pixel(lm.x, lm.y, width, height), width, mirrored)
        if is_visible(lm, VISIBILITY_THRESHOLD) else None
        for lm in pose.normalized
    ]
    for connection in CONNECTIONS:
        if points[connection.start] is not None and points[connection.end] is not None:
            cv2.line(frame, points[connection.start], points[connection.end], (0, 220, 0), 2)
    for point in points:
        if point is not None:
            cv2.circle(frame, point, 4, (0, 255, 255), -1)
    return sum(point is not None for point in points)


def print_sample(pose: PoseFrame) -> None:
    if not pose.detected:
        print(f"{pose.timestamp_ms} ms: no pose detected")
        return
    for index, name in ((0, "nose"), (11, "left shoulder"), (13, "left elbow"), (15, "left wrist")):
        image = pose.normalized[index]
        world = pose.world[index] if len(pose.world) > index else None
        print(
            f"{pose.timestamp_ms} ms | {index:2} {name:13} "
            f"image=({image.x:.3f}, {image.y:.3f}, {image.z:.3f}) "
            f"visibility={image.visibility!s} "
            f"world={None if world is None else (round(world.x, 3), round(world.y, 3), round(world.z, 3))}"
        )


def _number(value: float | None, suffix: str = "") -> str:
    return "--" if value is None else f"{value:.0f}{suffix}"


def _arm_lines(
    label: str, result: ArmResult, values: FeatureValues, progress: ArmProgress | None = None
) -> tuple[str, ...]:
    status = f"{label}: " + ("arm OK" if result.arm_available else "arm unavailable")
    status += ", torso OK" if result.torso_available else ", torso unavailable"
    displacement = values.elbow_displacement
    offset = "--" if displacement is None else f"{displacement[0]:+.2f}, {displacement[1]:+.2f}"
    lines = (
        status,
        f"Elbow {_number(values.elbow_angle, ' deg')}  Upper {_number(values.upper_arm_deviation, ' deg')}",
        f"Torso {_number(values.torso_inclination, ' deg')}  Vel {_number(values.elbow_angular_velocity, ' deg/s')}",
        f"Elbow offset ({offset}) torso lengths",
    )
    return (f"{label} reps: {progress.count}  {progress.phase.value}", *lines) if progress else lines


def draw_features(
    frame, pose: PoseFrame, features: CurlFrame, use_smoothing: bool, mirrored: bool,
    repetitions: RepetitionFrame | None = None,
) -> None:
    height, width = frame.shape[:2]
    panel_top = max(105, height - (145 if repetitions else 118))
    cv2.rectangle(frame, (0, panel_top), (width, height), (20, 20, 20), -1)
    for column, side in enumerate(panel_sides(mirrored)):
        result = features.left if side == "left" else features.right
        progress = (repetitions.left if side == "left" else repetitions.right) if repetitions else None
        elbow_index = 13 if side == "left" else 14
        values = result.smoothed if use_smoothing else result.raw
        x = 10 if column == 0 else width // 2 + 5
        for row, line in enumerate(_arm_lines(side[0].upper(), result, values, progress)):
            color = (0, 255, 255) if row == 0 and not result.arm_available else (235, 235, 235)
            cv2.putText(frame, line, (x, panel_top + 22 + 27 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1)
        if values.elbow_angle is not None and elbow_index < len(pose.normalized):
            elbow = pose.normalized[elbow_index]
            point = display_point(normalized_to_pixel(elbow.x, elbow.y, width, height), width, mirrored)
            if point is not None:
                label_x = min(point[0] + 8, width - 65)
                label_y = max(18, point[1] - 8)
                cv2.putText(frame, f"{values.elbow_angle:.0f} deg", (label_x, label_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)


def print_repetition_summary(rep: RepetitionResult) -> None:
    def fmt(value: float | None, digits: int = 1) -> str:
        return "unavailable" if value is None else f"{value:.{digits}f}"

    offset = rep.mean_elbow_displacement
    offset_text = "unavailable" if offset is None else f"({offset[0]:+.2f}, {offset[1]:+.2f})"
    print(f"\n{rep.arm.title()} arm: {rep.kind} repetition | {rep.start_ms}–{rep.end_ms} ms "
          f"| duration {rep.duration_ms} ms | {len(rep.samples)} frames")
    print(f"  Elbow: {fmt(rep.min_elbow_angle)}–{fmt(rep.max_elbow_angle)} deg "
          f"(ROM {fmt(rep.range_of_motion)} deg); curl {rep.curling_duration_ms} ms, "
          f"turn {rep.turning_pause_duration_ms} ms, lower {rep.lowering_duration_ms} ms")
    print(f"  Upper arm deviation: mean {fmt(rep.mean_upper_arm_deviation)}, "
          f"max {fmt(rep.max_upper_arm_deviation)} deg; "
          f"torso variation {fmt(rep.torso_inclination_variation)} deg")
    print(f"  Elbow offset: mean {offset_text}, max magnitude "
          f"{fmt(rep.max_elbow_displacement_magnitude, 2)} torso lengths; "
          f"angular velocity: mean {fmt(rep.mean_angular_velocity)}, "
          f"max absolute {fmt(rep.max_absolute_angular_velocity)} deg/s; "
          f"valid frames {rep.valid_frame_ratio:.0%}")


def run_squats(camera, args) -> int:
    """Acquire every camera frame while processing only the newest one with Lite."""
    from spotter_ml.exercises.squat.live import LiveSquats

    if args.capture_width:
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.capture_width)
    if args.capture_height:
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.capture_height)
    if args.capture_fourcc:
        accepted = camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.capture_fourcc))
        print(f"Camera FourCC {args.capture_fourcc}: setting accepted {bool(accepted)}", flush=True)
    requested_fps = 30
    request_accepted = bool(camera.set(cv2.CAP_PROP_FPS, requested_fps))
    reported_fps = camera.get(cv2.CAP_PROP_FPS)
    fourcc_value = int(camera.get(cv2.CAP_PROP_FOURCC))
    reported_fourcc = "".join(chr((fourcc_value >> (8 * i)) & 255) for i in range(4))
    print(f"Camera FPS: requested {requested_fps}; setting accepted {request_accepted}; "
          f"driver reports {reported_fps:.2f}, {int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))} {reported_fourcc!r}. "
          "Measured raw cadence follows.", flush=True)
    if args.capture_probe_seconds:
        stream = CaptureStream(camera).start()
        try:
            end = time.perf_counter() + args.capture_probe_seconds
            sequence = 0
            while time.perf_counter() < end:
                item = stream.next(sequence, timeout=.5)
                if item is not None:
                    sequence = item[0]
            print(f"Raw camera probe: {stream.stats()}", flush=True)
            return 0
        finally:
            stream.stop()

    try:
        squats = LiveSquats(args.view, args.visibility, external_capture=True,
                            experimental_form=args.experimental_form)
    except (OSError, ValueError) as error:
        camera.release()
        print(f"Squat models unavailable: {error}")
        return 1
    stream = None
    try:
        with PoseDetector(MODEL_PATH) as detector:
            cv2.namedWindow("Spotter - Squats", cv2.WINDOW_NORMAL)
            stream = CaptureStream(camera, sink=squats.capture_raw).start()
            sequence = 0
            previous_pose_ms = -1
            processed = skipped = 0
            posed_at = deque(maxlen=90)
            displayed_at = deque(maxlen=90)
            pose_durations = deque(maxlen=90)
            last_report = time.perf_counter()
            while True:
                item = stream.next(sequence)
                if item is None:
                    continue
                sequence, timestamp_ms, frame, missed = item
                skipped += missed
                if timestamp_ms <= previous_pose_ms:
                    # The real capture timestamps are not changed to satisfy VIDEO mode.
                    continue
                previous_pose_ms = timestamp_ms
                pose_start = time.perf_counter()
                pose = detector.detect(frame, timestamp_ms)
                pose_durations.append((time.perf_counter() - pose_start) * 1000)
                posed_at.append(time.perf_counter())
                processed += 1
                squats.update(pose, frame)
                display_frame = cv2.flip(frame, 1)
                if pose.detected:
                    draw_pose(display_frame, pose, mirrored=True)
                pose_fps = ((len(posed_at) - 1) / (posed_at[-1] - posed_at[0])
                            if len(posed_at) > 1 and posed_at[-1] > posed_at[0] else 0.0)
                raw = stream.stats()
                capture_warning = (raw['acquired'] >= 60 and
                                   (abs(raw['window_fps'] - 30) > .5 or raw['gaps_over_50_ms']
                                    or raw['interval_min_ms'] < 10))
                display_frame = squats.draw(display_frame, pose_fps, raw_fps=raw['window_fps'],
                                            dropped=skipped, capture_warning=capture_warning)
                cv2.imshow("Spotter - Squats", display_frame)
                key = cv2.waitKey(1) & 0xFF
                displayed_at.append(time.perf_counter())
                display_fps = ((len(displayed_at) - 1) / (displayed_at[-1] - displayed_at[0])
                               if len(displayed_at) > 1 and displayed_at[-1] > displayed_at[0] else 0.0)
                if key in (ord("q"), ord("Q")):
                    break
                if key in (ord("r"), ord("R")):
                    squats.reset()
                if key in (ord("d"), ord("D")):
                    squats.toggle_diagnostics()
                now = time.perf_counter()
                if args.capture_diagnostics and now - last_report >= 5:
                    frames, bytes_used, buffer_fps = squats.buffer_stats()
                    print(f"Capture: requested={requested_fps} reported={reported_fps:.1f} "
                          f"raw_total={raw['raw_fps']:.1f}fps raw_window={raw['window_fps']:.1f}fps "
                          f"interval_p50={raw['interval_median_ms']:.1f}ms "
                          f"interval_p95={raw['interval_p95_ms']:.1f}ms "
                          f"gaps_over_50ms={raw['gaps_over_50_ms']} acquired={raw['acquired']} "
                          f"pose={pose_fps:.1f}fps pose_p50={median(pose_durations):.1f}ms "
                          f"display={display_fps:.1f}fps processed={processed} skipped_for_pose={skipped} "
                          f"research_buffer={frames}frames/{bytes_used / 1024**2:.1f}MiB "
                          f"buffer_rate={buffer_fps:.1f}fps", flush=True)
                    last_report = now
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        print(f"Squat preview stopped: {error}")
        return 1
    finally:
        if stream is not None:
            stream.stop()
        else:
            camera.release()
        squats.close()
        cv2.destroyAllWindows()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Spotter live exercise preview")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0)")
    parser.add_argument("--visibility", type=float, default=0.6, help="feature visibility threshold (default: 0.6)")
    parser.add_argument("--alpha", type=float, default=0.3, help="EMA alpha (default: 0.3)")
    parser.add_argument("--diagnostics", action="store_true", help="print per-arm segmentation decisions every frame")
    parser.add_argument("--exercise", choices=("curl", "squat"), default="curl")
    parser.add_argument("--experimental-form", action="store_true",
                        help="show opt-in source-specific squat depth, back and heel predictions")
    parser.add_argument("--view", choices=("side", "front", "diagonal"), default="unspecified",
                        help="manually selected squat camera view")
    parser.add_argument("--capture-diagnostics", action="store_true",
                        help="print five-second raw camera, pose, display, and buffer measurements in squat mode")
    parser.add_argument("--capture-probe-seconds", type=float, default=0,
                        help="measure raw squat camera acquisition without pose processing or display")
    parser.add_argument("--capture-fourcc", choices=("MJPG", "YUY2"),
                        help="request a camera pixel format for squat capture")
    parser.add_argument("--capture-width", type=int, help="request squat camera width")
    parser.add_argument("--capture-height", type=int, help="request squat camera height")
    args = parser.parse_args()

    if not MODEL_PATH.is_file():
        print(f"Missing model: {MODEL_PATH}\nRun: .\\.venv\\Scripts\\python.exe -m scripts.setup.download_model")
        return 1
    if args.capture_probe_seconds < 0 or (args.capture_probe_seconds and args.exercise != "squat"):
        parser.error("capture probe requires squat mode and nonnegative duration")
    if args.experimental_form and args.exercise != "squat":
        parser.error("experimental form analysis requires --exercise squat")
    if ((args.capture_width is not None and args.capture_width <= 0)
            or (args.capture_height is not None and args.capture_height <= 0)):
        parser.error("capture dimensions must be positive")

    squats = None
    camera = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not camera.isOpened():
        print(f"Could not open camera {args.camera}. Check permissions or try --camera 1.")
        camera.release()
        return 1

    if args.exercise == "squat":
        return run_squats(camera, args)

    start = time.perf_counter()
    previous_time = start
    previous_timestamp_ms = -1
    failed_reads = 0
    use_smoothing = True
    mirrored = True
    try:
        with PoseDetector(MODEL_PATH) as detector:
            if args.exercise == "squat":
                from spotter_ml.exercises.squat.live import LiveSquats

                squats = LiveSquats(args.view, args.visibility)
            else:
                extractor = CurlFeatureExtractor(args.visibility, args.alpha)
                tracker = CurlRepetitionTracker(
                    diagnostic=(lambda record: print(format_diagnostic(record))) if args.diagnostics else None
                )
            while True:
                ok, frame = camera.read()
                if not ok:
                    failed_reads += 1
                    if failed_reads >= 5:
                        print("Camera stopped returning frames.")
                        return 1
                    continue
                failed_reads = 0
                now = time.perf_counter()
                timestamp_ms = next_timestamp_ms(int((now - start) * 1000), previous_timestamp_ms)
                previous_timestamp_ms = timestamp_ms
                pose = detector.detect(frame, timestamp_ms)
                if squats is not None:
                    squats.update(pose, frame)
                    display_frame = cv2.flip(frame, 1)
                    if pose.detected:
                        draw_pose(display_frame, pose, mirrored=True)
                    fps = 1.0 / (now - previous_time) if now > previous_time else 0.0
                    previous_time = now
                    squats.draw(display_frame, fps)
                    cv2.imshow("Spotter - Squats", display_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ord("Q")):
                        break
                    if key in (ord("r"), ord("R")):
                        squats.reset()
                    continue
                height, width = frame.shape[:2]
                features = extractor.analyze(pose, width, height)
                repetitions = tracker.update(features)
                for progress in (repetitions.left, repetitions.right):
                    if progress.completed is not None:
                        print_repetition_summary(progress.completed)
                # Mirroring is display-only: inference and features used the original frame.
                display_frame = cv2.flip(frame, 1) if mirrored else frame.copy()
                visible_count = draw_pose(display_frame, pose, mirrored) if pose.detected else 0
                status = "No pose detected" if not pose.detected else f"Pose detected ({visible_count}/33 drawn)"
                fps = 1.0 / (now - previous_time) if now > previous_time else 0.0
                previous_time = now
                cv2.putText(display_frame, f"FPS: {fps:.1f}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(display_frame, status, (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                mode = "smooth" if use_smoothing else "raw"
                orientation = "mirror" if mirrored else "normal"
                cv2.putText(display_frame, f"I: inspect  S: {mode}  M: {orientation}  R: reset  Q: quit", (12, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)
                draw_features(display_frame, pose, features, use_smoothing, mirrored, repetitions)
                cv2.imshow("Spotter - Pose Preview", display_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    break
                if key in (ord("i"), ord("I")):
                    print_sample(pose)
                if key in (ord("s"), ord("S")):
                    use_smoothing = not use_smoothing
                if key in (ord("m"), ord("M")):
                    mirrored = not mirrored
                if key in (ord("r"), ord("R")):
                    tracker.reset()
                    print("Repetition counts and active movements reset.")
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        print(f"Pose preview stopped: {error}")
        return 1
    finally:
        camera.release()
        if squats is not None:
            squats.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

