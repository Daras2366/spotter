# Spotter — Phase 2: standing curl features

This phase shows a single person's pose and real-time **standing bicep curl measurements** over a live webcam image. It uses Google's pretrained **Pose Landmarker Lite** model through the modern MediaPipe Tasks Vision API. It does not judge exercise form, count repetitions, or train a Spotter model.

## Run on Windows PowerShell

From this repository's root, use the existing Python 3.12 environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe download_model.py
.\.venv\Scripts\python.exe webcam.py
```

The model download is needed only once. If camera index 0 is unavailable, try:

```powershell
.\.venv\Scripts\python.exe webcam.py --camera 1
```

The feature visibility threshold defaults to **0.6** and the smoothing factor defaults to **0.3**. You can change them, for example:

```powershell
.\.venv\Scripts\python.exe webcam.py --visibility 0.7 --alpha 0.2
```

The preview is **mirrored by default**, like a selfie camera. Press **M** to switch between mirrored and unmirrored views. Press **S** to switch between raw and smoothed feature values. Both are calculated and remain available in code. Press **I** to print sample nose, shoulder, elbow, and wrist coordinates in the terminal. Press **Q** to close the preview. To run the automated tests:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider
```

The preview reads camera frames into memory, draws on them, and discards them. It does not save or transmit webcam footage. The only network operation is the explicit model download from [Google's MediaPipe model bucket](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task). The model file is ignored by Git.

## Files

| File | Responsibility |
| --- | --- |
| `download_model.py` | Downloads the official Lite `.task` model into `models/`. |
| `models/.gitkeep` | Keeps the otherwise empty model directory in Git. |
| `pose_detector.py` | Owns the CPU MediaPipe landmarker, converts BGR frames to RGB, runs synchronous VIDEO inference, and returns landmark data. Also holds small coordinate and timestamp helpers. |
| `geometry.py` | Pure functions for distances, vectors, angles, normalized displacement, and time-based angular velocity. Invalid inputs return `None`. |
| `curl_features.py` | Validates only the landmarks required for each curl feature, calculates left/right raw values, and maintains smoothing and velocity state. |
| `webcam.py` | Captures camera frames, mirrors only the preview, transforms overlay coordinates, shows FPS and curl measurements, and handles I/S/M/Q keys. |
| `tests/test_pose_utils.py` | Tests timestamp ordering, coordinate conversion, and visibility behavior without a camera. |
| `tests/test_geometry.py` | Checks known angles, invalid geometry, displacement, and angular velocity. |
| `tests/test_curl_features.py` | Checks visibility, camera aspect ratio, smoothing, and tracking-loss resets with synthetic poses. |
| `tests/test_webcam_display.py` | Checks mirrored pixel coordinates, overlay placement, panel order, and feature independence from display orientation. |
| `requirements.txt` | Records the package versions inspected in the existing environment. |
| `.gitignore` | Keeps the environment, caches, editor settings, and downloaded model out of Git. |

## What goes into the model

OpenCV supplies each camera frame as a `height × width × 3` NumPy array of 8-bit **BGR** pixels. `PoseDetector.detect` converts it to **RGB** because `mp.ImageFormat.SRGB` expects red, green, blue channel order. Passing BGR directly would swap red and blue and could degrade predictions. MediaPipe handles model-specific resizing and preprocessing internally; this project passes the full RGB frame, not a manually resized tensor.

The task is configured for **one pose**, **CPU**, and synchronous **VIDEO** mode. Each frame is processed before the next is sent. The frame receives a timestamp in integer milliseconds from a monotonic clock. If two frames fall in the same millisecond, the helper increments the value so timestamps strictly increase. VIDEO mode uses frame order and tracking across calls; wall-clock date/time is unnecessary.

## What comes out

`PoseDetector.detect(frame, timestamp_ms)` returns a `PoseFrame` with:

- `timestamp_ms`: the timestamp supplied for that frame.
- `normalized`: 33 `Landmark` records when a person is found, otherwise an empty tuple. Each record has `x`, `y`, `z`, and `visibility`. Image `x` and `y` are relative to width and height: `(0, 0)` is the top left and `(1, 1)` the bottom right. `z` estimates depth relative to the hip center; smaller values are closer to the camera. Values can fall outside the image, so the drawing helper skips off-screen points.
- `world`: 33 corresponding 3D `Landmark` records when available, otherwise an empty tuple. `x`, `y`, `z` are estimated positions in meters with the hip center as origin. These are model estimates, not calibrated physical measurements.
- `detected`: `True` when normalized landmarks are present.

`visibility` is the model's estimate, from 0 to 1, that a landmark is visible rather than hidden or out of frame. The skeleton preview still draws a point and its connections only when visibility is at least 0.5 and the point lies on screen. Curl feature calculations use a separate, configurable 0.6 threshold. If no pose is detected, there are no points to draw. Pressing I prints a few sample coordinates and their visibility values so you can inspect the data directly.

The pretrained model already learned to estimate body landmarks before this project. Running it on a frame is **inference**: the fixed model weights turn pixels into pose estimates. Later Spotter phases can use sequences of these landmarks as inputs to custom models trained to recognize specific curl, squat, or shoulder-press mistakes. Those custom models are separate from this pretrained pose estimator.

## Standing curl feature engineering

**Feature engineering** turns raw landmark positions into a smaller set of measurements with direct motion meaning. Raw x/y positions change when you move within the camera frame or use a different resolution. Joint angles and body-scaled offsets are easier to compare across frames and people. These measurements are **inputs for future ML work**, not scores or exercise decisions.

The curl extractor uses these MediaPipe landmark indices on **each side independently**: shoulder 11/12, elbow 13/14, wrist 15/16, hip 23/24. Each feature checks only the points it needs. A hidden wrist makes that arm's elbow angle unavailable, while its torso inclination can still be measured if shoulder and hip are visible. A hidden leg or face does not block curl features. If a required point has visibility below the threshold, an invalid coordinate, or lies outside the frame, the feature becomes `None` and the overlay shows `--`. This includes out-of-frame shoulder or hip points even if MediaPipe reports high visibility: they cannot form a valid 2D torso feature here. The overlay says **arm unavailable** when the shoulder, elbow, and wrist cannot form a valid angle; it says **torso unavailable** when the shoulder and hip cannot form a valid torso axis. An occluded joint can still receive an in-frame estimated coordinate and a nonzero visibility score; filtering cannot guarantee that such estimates are accurate. If an arm is hidden, reposition the camera or body before relying on its measurements.

All 2D geometry uses **floating-point image pixel coordinates**: `x_px = x_normalized × frame_width`, `y_px = y_normalized × frame_height`. Image x points right; image y points down. A normalized x difference of 0.1 spans 64 pixels in a 640-wide image, while a normalized y difference of 0.1 spans 48 pixels in a 480-high image. Using the raw normalized values as equal-length axes would distort angles. We retain MediaPipe's 3D `world` landmarks in `PoseFrame` for future comparison; Phase 2 features use the 2D image projection.

| Feature, per side | Definition | Units / interpretation |
| --- | --- | --- |
| Elbow flexion angle | Angle at elbow between elbow→shoulder and elbow→wrist | Degrees, 0–180; around 180 for a straight arm. |
| Upper arm deviation | Angle between shoulder→elbow and shoulder→hip | Degrees, 0–180; 0 when the upper arm points along the torso toward the hip. |
| Torso inclination | Angle between hip→shoulder and image vertical **up** | Degrees, 0–180; 0 for an upright torso in a level camera view. |
| Elbow displacement | `(elbow_x - shoulder_x, elbow_y - shoulder_y) / shoulder–hip distance` | Dimensionless 2D vector in torso lengths; x positive right, y positive down. It is an instantaneous shoulder-relative offset, not motion since the previous frame. |
| Elbow angular velocity | `(current raw elbow angle - previous raw elbow angle) / elapsed seconds` | Signed degrees/second; negative while flexing, positive while extending. Unavailable on the first valid frame or after a gap. |

For an angle, the code creates two vectors from the relevant points. It divides each by its length to make a unit vector, computes their **dot product**, clamps it to [-1, 1] for numerical safety, and applies `acos` to get an angle. A zero-length vector has no direction, so its angle is unavailable. Distance uses the Pythagorean theorem. Dividing elbow displacement by shoulder–hip length reduces dependence on camera distance and person size; it does not make the measurement perfectly view independent.

The camera should be **level**, stationary, and roughly at torso height, with the working arm and torso visible in a **side or three-quarter view**. Image vertical then approximates gravity. A tilted camera changes the torso inclination. A side view can hide the far arm; its measurements will correctly show as unavailable. Moving toward or away from the camera, body rotation, and perspective can change 2D measurements. The left/right labels refer to the person's anatomical sides from MediaPipe, not the left/right halves of the displayed image. For a person facing the camera, the mirrored panel places anatomical left on screen left; the unmirrored panel reverses that order. A side view may not follow this simple left/right screen convention.

### Mirrored preview and original coordinates

`webcam.py` sends each **original unmirrored frame** to MediaPipe and calculates features from the original landmark coordinates. Only then does it flip a separate display frame horizontally. Overlay points use `display_x = frame_width - 1 - original_x` in mirror mode; y stays the same. This moves the skeleton and elbow angle labels onto the flipped person without changing anatomical landmark indices 11/12, 13/14, and so on. FPS text, controls, feature values, and angle labels are drawn **after** the flip, so letters remain readable. M changes only presentation: raw/smoothed values, velocity history, and future ML inputs keep the original coordinate system.

## Smoothing and tracking gaps

The `ExponentialMovingAverage` (EMA) uses `new_smoothed = alpha × current_raw + (1 - alpha) × previous_smoothed`. With the default alpha of 0.3, it reduces frame-to-frame jitter but responds more slowly to fast curls. A smaller alpha is smoother and has more **latency**; alpha 1 shows raw values. The first available value initializes the smoother. Each feature's raw and smoothed values are exposed in `CurlFrame.left/right.raw/smoothed`.

Velocity uses the **raw** elbow angles and actual millisecond timestamp differences. It is then smoothed separately for display. Missing points reset that feature's smoothing; losing the elbow angle also clears previous-angle state. A frame gap above 500 ms resets all feature state, so the extractor does not turn a long tracking interruption into a misleading velocity. Missing values remain `None`, never zero-filled.

In a future phase, sequences of these features and their availability indicators can become training inputs to custom ML classifiers for specific curl mistakes. This phase produces measurements only: there are no labels, thresholds for exercise quality, repetition counts, recordings, or trained Spotter classifiers.

## Manual check

Automated tests do not open a camera. On a machine with a webcam, run the preview and check that the skeleton follows one person, the FPS/status and feature values update, M changes only the preview orientation (not feature numbers), S switches raw/smoothed display, I prints coordinates, and Q closes the window and releases the camera. Try hiding only a wrist, then only a hip, to see the independent availability messages. If the camera cannot open, check Windows camera permissions, close other apps using it, or try another `--camera` index. Poor lighting, an occluded body, or standing partly out of frame may produce unavailable features or no detection.

MediaPipe reference: [Pose Landmarker guide](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker?tab=Python).
