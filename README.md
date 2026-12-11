# Spotter

Spotter is a pose-based exercise research project with single-person webcam prototypes for standing curls and bodyweight squat counting. Squat mode can show experimental heel-lift research feedback when the original frozen model and capture requirements are met. Independent external validation is pending.

## Live frontend quick start

The Live Session route uses the existing local Python squat models. Dashboard and history still show clearly labeled demo data. From the repository root, install `requirements.txt` in Python 3.12 and ensure the existing Lite bundle and frozen ALEX/Zenodo artifacts are present. Start the backend in one PowerShell window:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

In a second PowerShell window:

```powershell
cd frontend
npm ci
npm run dev
```

Open `http://127.0.0.1:5173/live-session`, select **Start session**, and grant camera access. Vite uses port 5173 and stops if it is occupied. Use a clear side view with your whole body and feet in frame. The frontend requests a 30 FPS camera mode for preview and submits distinct frames to Lite inference at no more than 15 FPS. Browser feedback uses experimental ALEX depth and Zenodo back/heel pose models; it does not run the frozen Tasks Full heel classifier, whose original raw-capture contract requires genuine 30 FPS. The original webcam program remains available with `.\.venv\Scripts\python.exe webcam.py --exercise squat --view side --camera 0 --experimental-form`. For an alternate backend address, copy `frontend/.env.example` to `frontend/.env.local` and edit its URLs, then allow the frontend origin with `SPOTTER_ALLOWED_ORIGINS`. See [backend protocol](backend/README.md) for message shapes and limitations.

## Quick start (Windows PowerShell)

Use Python 3.12 from the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe download_model.py
.\.venv\Scripts\python.exe webcam.py
```

The model download fetches Google's MediaPipe Pose Landmarker Lite into ignored `models/`. Press **Q** to close the webcam; **M**, **S**, **I** and **R** control preview orientation, displayed values, coordinate diagnostics and count reset. See [live curl details](#live-curl-prototype) for camera options and limitations.

## Live squat prototype

After installing the environment and downloading the public Lite bundle in the quick start, run:

```powershell
.\.venv\Scripts\python.exe webcam.py --exercise squat --view side --camera 0
.\.venv\Scripts\python.exe -m squat_replay --synthetic
```

For camera diagnostics, run `.\.venv\Scripts\python.exe webcam.py --exercise squat --view side --camera 0 --capture-diagnostics`. A raw-only five-second probe is `.\.venv\Scripts\python.exe webcam.py --exercise squat --view side --camera 0 --capture-probe-seconds 5`. The probe requests 30 FPS, prints the driver-reported mode, and measures delivered frame intervals without Lite pose processing or display. `--capture-width`, `--capture-height`, and `--capture-fourcc MJPG` can request alternate camera modes; check the *reported* mode because a driver may ignore a request.

Set a stable camera roughly perpendicular to your direction of movement. Keep your whole body, including both feet, in frame with even lighting. Start standing and return to standing between repetitions. Use `--camera 1` for another camera. Select the actual view explicitly. **R** resets counts and feedback, and **Q** exits. The mirror affects the preview only.

The counter uses visible hip, knee and ankle landmarks and timestamped knee-angle changes. One visible knee is sufficient for counting; the display states that form evidence is limited when only one is available. It shows movement phase, completed repetitions and partial attempts. The defaults in `squat_tracker.Settings` include a 12° start drop, 40° full excursion, 155° standing threshold, 80% recovery and 500 ms tracking timeout. A partial attempt now requires a more substantial or sustained knee bend so short stance changes do not increment it. These are tunable segmentation heuristics. Extended failures or overlong attempts clear the current cycle and preserve completed counts. The historical Random Forest event model requires the original feature, sampling, window and artifact contracts and is outside the live counting path.

**Optional heel-lift research feedback.** Place the original trusted, locally frozen files at `data/models/phase8b6_tasks_full_v1/frozen_heel_lift.json` and `data/models/phase8b6_tasks_full_v1/frozen_heel_lift.joblib`. Keep them local under the source terms. The original manifest must match the model SHA-256, version, feature order, feature width, preprocessing, and threshold, and must specify the original side-view Tasks Full contract. Supply Google's official Pose Landmarker Full float16 v1 at `models/pose_landmarker_full.task`. Its SHA-256 must be `4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad`. See the [frozen model guide](squat_errors/phase8b6.md).

A completed side-view rep can produce an experimental source-criterion detection or non-detection with an uncalibrated score, or an explicit abstention. A dedicated camera thread captures every delivered raw frame into a bounded in-memory buffer while Lite processes only the newest frame. The research path uses every unique real capture in the repetition, checks measured FPS within 0.5 of 30 and each inter-frame interval between 10 and 50 ms, then reprocesses with a fresh Full CPU VIDEO estimator. It uses measured FPS for feature resampling, as the offline contract does. The completion frame is included. Lower camera rates, gaps, occlusion, or an interval longer than the 768 MiB raw-frame buffer produce abstentions. At 1080 by 1920, that cap holds about 129 frames. Full inference uses one background worker; a rep completed while that worker is busy receives an abstention. No frames are saved or uploaded. Counting works with Lite alone. Recorded-input validation showed 1.9–2.4 seconds for post-rep Full inference on 64–79 frame repetitions, above the proposed 500 ms target. Physical webcam feedback remains to be checked by the owner. The optional `--experimental-form` mode also runs frozen ALEX depth and Zenodo back/heel pose models on the Lite stream; the browser route uses this mode.

Replay accepts a local JSON array of strictly increasing observations with `timestamp_ms`, `left`, and `right`. Knee angles are in degrees and missing angles use `null`.

```powershell
.\.venv\Scripts\python.exe -m squat_replay --observations "C:\path\to\squat_observations.json"
```

The synthetic smoke test exercises the same tracker as the webcam. For a fully annotated recording, add `--expected-ends "C:\path\to\endpoints.json"` with a JSON array of independently marked repetition end timestamps in milliseconds. Replay reports matched, missed and extra events, precision, recall, F1 and per-clip count absolute error using a 500 ms match tolerance by default. For a manual check, try slow and fast full squats, a paused squat, a shallow attempt, a brief occlusion and a longer tracking loss. Check that standing and small movements do not increment the count, the previous count survives loss, and reset clears the displayed rep and feedback. Then check side-view research feedback with the original files and confirm an unsupported view or missing artifact produces an abstention.

## Repository layout

| Path | Purpose |
| --- | --- |
| `frontend/` | TanStack Start app with a live squat route and demo dashboard/history |
| `backend/` | Local FastAPI WebSocket adapter over the existing squat pipeline |
| Root Python files | Live exercise capture, pose detection, geometry and repetition tracking |
| `offline/` | REHAB24-6 video acquisition, preprocessing and squat event data |
| `training/` | Historical squat counting and event detection experiments |
| `form/` | Phase 7 source-correct/incorrect squat classification |
| `dataset_audit/` | Dataset inventory, acquisition checks and REHAB26 preparation |
| `squat_errors/` | REHAB26 and ALEX source-criterion training, evaluation and offline video testing |
| `static_squats/` | Separate Zenodo static-image experiments |
| `annotations/` | Proposed annotation contract and **synthetic** examples |
| `curl_offline.py`, `curl_labels.py`, [curl guide](CURL_RESEARCH.md) | Offline curl features, conservative label handling and source audit |
| `tests/` | Automated tests |
| `data/`, `reports/`, `models/*.task` | Local datasets, derived results, weights and downloaded model files; Git-ignored |

Acquisition, preprocessing, training, evaluation and offline inference remain separate commands. Historical model results remain in their phase reports; the current Tasks Full research contrasts and the ALEX baselines are distinct models with different targets.

## Offline research results

| Experiment | Main result | Evaluation limit |
| --- | --- | --- |
| Squat event counting ([guide](training/README.md)) | RF event F1 **0.706** on seven development people | Separate earlier two-person test was already examined; fresh external test pending |
| Phase 7 binary form ([guide](form/README.md)) | Logistic incorrect-class F1 **0.662** | Nine source participants; no named mistake labels |
| REHAB26 Tasks Full contrasts ([guide](squat_errors/phase8b6.md)) | Depth XGBoost F1 **0.595**; heel RF F1 **0.905** | Five participant-held-out folds of staged source classes |
| Zenodo static images ([guide](static_squats/README.md)) | Pose XGBoost macro F1 **0.918** | Similarity groups are not verified people |
| ALEX lateral poses ([guide](squat_errors/phase8b8.md)) | Flat-feet RF F1 **0.430**; hips-below-knees Logistic balanced accuracy **0.719** | Recording-grouped folds; participant IDs and data license unverified |

These scores describe different labels and evaluation units; they are not directly comparable and do not establish a deployed mistake detector. ALEX's hips-below-knees and flat-feet criteria were **not** merged with REHAB26 depth or heel-lift classes.

## Curl research status

The [standing curl research guide](CURL_RESEARCH.md) records a real 30-video, 15-subject Multi-View Fitness side-view pilot and exploratory subject-grouped **clip-level binary** results (Logistic bad-class F1 0.741; balanced accuracy 0.757 on 29 usable clips). It also reports exploratory `good`/`elbow`/`shoulder` recording models trained on 85 pose recordings (grouped-CV macro F1 1.000) and a separate lean-back frame model on 604 rows (frame-CV macro F1 .998). These scores do not establish unseen-person or coaching performance. Offline inference on all 30 Multi-View clips is technically compatible but shows severe domain shift; models are **not** connected to the webcam. Dataset-specific training rights remain unclear, and no valid counting benchmark exists. Existing live left/right counts are unchanged.

```powershell
.\.venv\Scripts\python.exe -m curl_named_train
.\.venv\Scripts\python.exe -m curl_named_infer --video data\raw\my_curl.mp4 --output reports\curl\named_single.json
```

Models and detailed evaluation are saved locally in ignored `models/research_curl/`. Source recordings and reports remain ignored under `data/` and `reports/`.

The [curl domain-shift comparison](CURL_RESEARCH.md#domain-shift-comparison) tests three compact feature sets on the same recording folds and cached 30-video poses. None earned promotion over the original research model: active-arm variants remove far-arm missingness but remain shifted or become mirror-sensitive. Run `.\.venv\Scripts\python.exe -m curl_domain_shift` to reproduce the comparison without reprocessing cached videos.

## Reproduce offline experiments

The commands below reuse existing local data and prepared artifacts, subject to each source's terms and the ALEX limitations below. Source acquisition, exact preparation steps and full model settings are in the linked guides. Do not add raw files or weights to Git.

```powershell
.\.venv\Scripts\python.exe -m training.phase6c
.\.venv\Scripts\python.exe -m form.experiment
.\.venv\Scripts\python.exe -m squat_errors.tasks_full_experiment
.\.venv\Scripts\python.exe -m squat_errors.alex_gym
.\.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider
```

For an **offline, manually segmented side-view squat video** with completed repetition intervals in the [CSV template](squat_errors/external_annotations_template.csv):

```powershell
.\.venv\Scripts\python.exe -m squat_errors.video_test --video "C:\path\to\clip.mp4" --view side --reps "C:\path\to\clip_reps.csv" --pose-estimator tasks_full --model-set tasks_full_v1 --output "reports\clip_tasks_full.json"
```

This CLI does not discover repetitions or provide validated coaching advice. See the [Tasks Full guide](squat_errors/phase8b6.md) for model acquisition and input requirements.

## Data use

[REHAB24-6](https://zenodo.org/records/13305826) and [REHAB26-ViewAngles](https://zenodo.org/records/23018128) are CC BY-NC 4.0 research sources. The [Zenodo Squat Dataset](https://zenodo.org/records/17558630) is CC BY 4.0. The [ALEX-GYM-1 repository](https://github.com/AhmedYasserrr/ALEX-GYM-1) publicly links processed data but does not establish a dataset training or model redistribution license; its local squat spreadsheet's provenance is also unverified. ALEX training here is private, noncommercial, exploratory work and is not a claim of verified permission. Dataset and participant media, annotations, derived arrays, predictions, generated reports and weights stay local and Git-ignored. See the [dataset audit](dataset_audit/README.md) for source-specific limits.

## Roadmap

1. Obtain independent people and trainer-reviewed per-repetition present/absent/unknown mistake labels, plus verified data rights.
2. Validate squat counting and experimental heel-lift feedback on fresh participants and camera settings.
3. Pursue curl mistake detection and shoulder-press analysis only after suitable labels and independent evaluation exist.

## Live curl prototype

This phase shows a single person's pose, real-time **standing bicep curl measurements**, and independent left/right repetition counts over a live webcam image. It uses Google's pretrained **Pose Landmarker Lite** model through the modern MediaPipe Tasks Vision API. It does not judge exercise form or train a Spotter model.

### Run on Windows PowerShell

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

To inspect repetition decisions live, run:

```powershell
.\.venv\Scripts\python.exe webcam.py --diagnostics
```

This prints one line per arm and camera frame with its timestamp, raw/smoothed elbow angle and angular velocity, current state (including transitions), count, and the reason a movement is still pending, rejected, or completed. It does not save frames or diagnostic lines. Terminal output can reduce preview FPS while enabled.

The preview is **mirrored by default**, like a selfie camera. Press **M** to switch between mirrored and unmirrored views. Press **S** to switch between raw and smoothed feature values. Both are calculated and remain available in code. Press **I** to print sample nose, shoulder, elbow, and wrist coordinates in the terminal. Press **R** to reset both repetition counts and any active movements. Press **Q** to close the preview. To run the automated tests:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider
```

The preview reads camera frames into memory, draws on them, and discards them. It does not save or transmit webcam footage. The only network operation is the explicit model download from [Google's MediaPipe model bucket](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task). The model file is ignored by Git.

## Live path files

| File | Responsibility |
| --- | --- |
| `download_model.py` | Downloads the official Lite `.task` model into `models/`. |
| `models/.gitkeep` | Keeps the otherwise empty model directory in Git. |
| `pose_detector.py` | Owns the CPU MediaPipe landmarker, converts BGR frames to RGB, runs synchronous VIDEO inference, and returns landmark data. Also holds small coordinate and timestamp helpers. |
| `geometry.py` | Pure functions for distances, vectors, angles, normalized displacement, and time-based angular velocity. Invalid inputs return `None`. |
| `curl_features.py` | Validates only the landmarks required for each curl feature, calculates left/right raw values, and maintains smoothing and velocity state. |
| `repetition_tracker.py` | Tracks each arm through curl phases, buffers timestamped raw/smoothed features, and produces repetition summaries without camera or UI dependencies. |
| `webcam.py` | Captures camera frames, mirrors only the preview, transforms overlay coordinates, shows FPS, curl measurements, counts and phases, and handles I/S/M/R/Q keys. |
| `tests/test_pose_utils.py` | Tests timestamp ordering, coordinate conversion, and visibility behavior without a camera. |
| `tests/test_geometry.py` | Checks known angles, invalid geometry, displacement, and angular velocity. |
| `tests/test_curl_features.py` | Checks visibility, camera aspect ratio, smoothing, and tracking-loss resets with synthetic poses. |
| `tests/test_webcam_display.py` | Checks mirrored pixel coordinates, overlay placement, panel order, and feature independence from display orientation. |
| `tests/test_repetition_tracker.py` | Checks full/partial repetitions, pauses, slow motion, noise, tracking loss, independent arms, diagnostics, resets, and feature aggregation with synthetic sequences. |
| `tests/test_repetition_dynamics.py` | Runs realistic timestamped sequences through Phase 2 style EMA at several frame rates. |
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

These features now support an offline, source-specific clip-level binary pilot described in the [curl guide](CURL_RESEARCH.md). The live path still segments and counts repetitions only; it has no trained Spotter mistake classifier or live quality prediction.

## Repetition segmentation and counting

A **finite state machine** keeps one current movement phase per arm. Each timestamped feature frame advances the arm through `acquiring → extended / ready → curling → upper turning point → lowering → completed repetition`. This is **temporal segmentation**: finding the start, turning point and end of one movement in a stream of frames. `completed repetition` is emitted for one update, then the tracker returns to ready for the next movement. The two arms have independent state, counts and active buffers.

The tracker uses the **smoothed elbow angle and angular velocity** to detect motion. It first waits for a settled angle over both several observations and a minimum time, so it does not count a curl that was already underway when tracking began. While ready, it retains the highest recent angle as the start position. A sufficient smoothed angle drop starts a curl. It then tracks local minima in both raw and smoothed angles. A turning point needs a smoothed rise of 5°, or a raw rise of 5° corroborated by at least 2° of smoothed rise. A minimum amplitude and the reversal establish lowering. Completion needs a raw return from the minimum, a smoothed rise, and the minimum elapsed duration. Smoothed angular velocity helps show settling and turning, but a slow curl can advance using cumulative angle change. Pauses at the top do not create extra counts. **Hysteresis** means the start, turn and return use different margins, preventing small back-and-forth angle jitter from rapidly switching phases or duplicating counts. A reversed movement below the minimum amplitude is rejected and the tracker returns to ready instead of remaining stuck in curling.

Partial repetitions are kept: a movement does not need to reach a perfect elbow angle. A detected movement with at least the minimum amplitude and enough return can count as `partial`; one with at least `full_rom` of observed raw or smoothed angle change is labeled `full`. These labels describe **movement extent only**. They are not exercise correctness judgments, mistake thresholds, or medical guidance. Retaining partial repetitions matters because a future supervised model may need examples of limited range of motion instead of silently dropping them.

`RepetitionSettings` in `repetition_tracker.py` holds the defaults below. These can be changed when constructing `CurlRepetitionTracker(settings)` for webcam or later offline video processing. The webcam currently uses the documented defaults.

| Parameter | Default | Meaning |
| --- | ---: | --- |
| `settle_samples` | 2 | Consecutive settled comparisons before arming (three observed frames including the first). |
| `settle_duration_ms` | 150 ms | Minimum elapsed stable time before arming; reduces frame-rate dependence of the settling check. |
| `settle_angle_tolerance` | 4° | Maximum change between settled samples and from the start of the settling window. |
| `settle_velocity` | 15°/s | Maximum absolute angular velocity for the settled check; also helps identify the upper turning point. |
| `start_drop` | 8° | Minimum angle drop from the ready peak to start curling. |
| `turn_hysteresis` | 5° | Required rise from the lowest angle to enter lowering. |
| `turn_smoothed_confirmation` | 2° | Smoothed rise required when a raw-angle reversal provides early turning evidence. |
| `min_amplitude` | 14° | Minimum observed curl angle change eligible to count, using the larger of raw and smoothed excursion after a smoothed start. |
| `min_return` | 8° | Minimum raw rise from the lowest angle before completion. |
| `return_fraction` | 0.65 | Required fraction of observed curl amplitude recovered in raw angle; both return rules must pass. |
| `full_rom` | 80° | Observed angle change at which a detected repetition is labeled `full`. |
| `min_duration_ms` | 250 ms | Minimum start-to-end time before completion. |
| `max_gap_ms` | 500 ms | Larger timestamp gap invalidates an unfinished repetition. |

The earlier 25° smoothed-amplitude gate and 20° return gate excluded shallow partials. EMA can reduce or delay observed amplitude, especially in fast cycles; using only smoothed extrema can miss a turn or return. The older tracker also stayed in `curling` after a too-small movement reversed. The new raw/smoothed cross-checks and rejection reset address these cases without removing the smoothed start gate, turn hysteresis, and minimum duration. The tradeoff is that persistent landmark noise with a sustained 14° excursion could still resemble a shallow repetition, while genuine movements smaller than 14° are intentionally ignored. The settle check reduces accidental counting when tracking starts mid-curl, but a camera cannot always distinguish a perfectly still arm from extremely slow motion. If the elbow angle becomes unavailable or a frame gap exceeds 500 ms, the unfinished attempt is discarded and the arm waits to settle again. Previously completed counts remain. R clears both counts and active state.

To repeat manual checks, start with a visible arm and hold it still briefly. Run one shallow curl of roughly 18–25° and return toward its starting angle without needing full extension. Next try a 5–10 second curl, then a controlled 1–2 second curl. Watch each arm's state and count, and repeat with `--diagnostics` to see whether a missing count was caused by acquisition, start drop, amplitude, turn confirmation, return, duration, or visibility. These are **movement segmentation thresholds**, not standards for correct exercise form.

Each completed `RepetitionResult` contains anatomical arm identity, kind, start/end timestamps, duration, minimum/maximum raw elbow angle, raw range of motion, mean/maximum raw upper-arm deviation, raw torso-inclination variation, mean 2D elbow displacement and maximum displacement magnitude (in torso lengths), mean signed and maximum absolute raw angular velocity, curling/upper-turn/lowering durations, and `valid_frame_ratio`. Curling duration runs from the ready peak to the minimum angle. Upper-turn duration runs from that minimum to the first confirmed rise; lowering duration runs from that rise to completion. These are frame-timestamp intervals, so a pause before the first confirmed rise appears in upper-turn duration. The valid-frame ratio is the fraction of buffered frames with all four **raw spatial measurements** available: elbow angle, upper-arm deviation, torso inclination, and 2D displacement. Angular velocity is excluded because it is naturally unavailable on the first frame of a sequence. A statistic is `None` if none of its samples have that measurement; missing values are never changed to zero. `samples` keeps every active repetition's timestamped **raw and smoothed** `FeatureValues` in order, ready for future temporal ML work. The webcam prints a readable summary when a repetition completes. Results exist in memory only and are not saved.

These repetition-level summaries and sequences can later become inputs to supervised ML models trained on labeled examples of **specific curl mistakes**. Segmentation decides which frames belong to one repetition; it does not assign a correctness label.

## Manual check

Automated tests do not open a camera. On a machine with a webcam, run the preview and check that the skeleton follows one person, the FPS/status and feature values update, M changes only the preview orientation (not feature numbers), S switches raw/smoothed display, I prints coordinates, R clears counts, and Q closes the window and releases the camera. Check that each arm's count and phase update independently and that a completed repetition prints a terminal summary. Try hiding only a wrist, then only a hip, to see the independent availability messages. If the camera cannot open, check Windows camera permissions, close other apps using it, or try another `--camera` index. Poor lighting, an occluded body, or standing partly out of frame may produce unavailable features or no detection.

MediaPipe reference: [Pose Landmarker guide](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker?tab=Python).
