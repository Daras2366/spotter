# Spotter — through Phase 7

Spotter is a learning project for pose-based exercise analysis. Its eventual goal is to identify specific mistakes in bicep curls, bodyweight squats, and dumbbell shoulder presses using trained models. **The current live webcam application is a standing-curl prototype with a handcrafted repetition tracker.** The Random Forest and Phase 6C GRU are **offline squat completion-event experiments**. Phase 7 adds an **offline binary correct/incorrect squat-form benchmark** from the dataset's original repetition labels. None of these trained models is integrated into the webcam application, and no model identifies named exercise mistakes yet.

## Current architecture and status

`webcam.py → pose_detector.py → curl_features.py → repetition_tracker.py` is the live, single-person curl path. It displays pose landmarks, measurements, and heuristic counts without recording camera video. The separate offline path is `dataset_audit → offline video/annotation processing → training causal windows → rule, Random Forest and GRU event evaluation`, with `form` aggregating source-annotated squat repetitions for the Phase 7 binary benchmark. It reads licensed squat recordings from local ignored storage. The curl tracker does not generate squat ground truth.

The [dataset inventory](dataset_audit/inventory.json) covers MM-Fit, REHAB24-6, Fit3D, QEVD, Multi-View Fitness, Fitness-AQA, and EC3D; [audit details](dataset_audit/README.md) distinguish confirmed, unverified, and unavailable fields. The pilot uses [REHAB24-6](https://zenodo.org/records/13305826), whose record states CC BY-NC 4.0 and academic/nonprofit noncommercial use. Source media, annotations, participant-level processed data, plots, and model weights stay local and Git-ignored. The annotation table has 195 squat reps across 9 people (134 correct, 61 incorrect); **correctness was not a training target in Phase 6, but is the original source target for Phase 7.** [Offline processing](offline/README.md) covers acquisition, frame alignment, validity masks, and generated files; [training](training/README.md) covers repetition-event experiments; [form classification](form/README.md) covers Phase 7 features, source audit, nested validation and limitations.

## Reproduce the offline experiment (PowerShell)

Run from the repository root with Python 3.12. The annotation download is small; acquiring the Camera17 MP4s requires approximately 187 MB from the official archive and agreement with its usage terms. The pretrained MediaPipe model is also required for extraction. Existing source and processed data are reused by the commands.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe download_model.py
.\.venv\Scripts\python.exe -m dataset_audit.download_metadata
.\.venv\Scripts\python.exe -m offline.acquire_squats --download
.\.venv\Scripts\python.exe -m offline.process_all_squats
.\.venv\Scripts\python.exe -m training.error_analysis
.\.venv\Scripts\python.exe -m training.phase6c
.\.venv\Scripts\python.exe -m training.decoder_sensitivity
.\.venv\Scripts\python.exe -m training.inference_benchmark
.\.venv\Scripts\python.exe -m form.features
.\.venv\Scripts\python.exe -m form.eda
.\.venv\Scripts\python.exe -m form.experiment
.\.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider --basetemp=.test_tmp
```

The acquisition command reports the remaining download size and verifies existing files by ZIP CRC. Processing saves original frame indices, source annotations, pose landmarks, feature values and masks in `data/processed/`. The preserved Phase 6 benchmark command, `python -m training.experiment`, saves its old split, configuration, test scores and model under ignored `reports/phase6/` and `data/models/phase6/`; it is **not part of the Phase 6C experimentation commands** because that earlier held-out test has already been examined. Phase 6C writes only local development-fold reports and checkpoints under `reports/phase6c/` and `data/models/phase6c/`.

## Initial squat benchmark

Nine Camera17 videos represent **9 unique people, 195 unique repetitions, and 30,028 decoded frames**. Camera18 is excluded from training because a second view of the same repetition is not an independent example. Seed 42 assigns people 1, 3, 4, 6, 7, 8, 9 to development and people 2, 5 to a held-out test. Model and decoder settings use leave-one-person-out validation within development; median imputation is fit on training people only. Targets come from the original annotation endpoints. Only annotated intervals supply positive or negative supervised frames; unknown footage is excluded from training and unscored for event false positives.

| Held-out metric, 2 people / 42 reps | Random Forest | Squat rule |
| --- | ---: | ---: |
| Event precision / recall / F1 (±15 frames) | 0.638 / 0.714 / 0.674 | 0.714 / 0.714 / 0.714 |
| Matched / extra / missed events | 30 / 17 / 12 | 30 / 12 / 12 |
| Count MAE / exact-count accuracy | 2.5 / 0 of 2 | 0.0 / 2 of 2 |
| Mean matched-event latency | −279 ms | −290 ms |

These are preliminary results from just **two held-out participants**, so they are not a reliable estimate for new users or camera settings. A perfect total count can hide poor timing: on person 5, the rule predicted 20 events for 20 source reps but matched only 8; 12 predictions were extra and 12 true events were missed. Events outside verified repetition intervals remain unscored because idle activity has no independent label; a false-events-per-idle-minute rate cannot be computed. The benchmark does not assess squat correctness or specific mistakes.

Phase 6C adds **development-only error analysis and a small causal GRU comparison**. Its seven development participants are separate from the two people already evaluated in Phase 6; those earlier test people are no longer a fresh final test in the project-level sense. See the [training guide](training/README.md) for sequence shapes, training commands, losses, event plots and model comparison. The remaining work is independent external evaluation, verified activity/idle labels and, only when credible labels exist, form-error classifiers. No temporal model is integrated live.

On the seven development participants, the frozen RF reproduced event F1 **0.706**; the squat rule scored **0.569** and the 45/120-frame causal GRUs scored **0.505/0.502** with predefined decoder settings. The GRUs had lower count MAE but many more missed and extra events. The RF remains the recommended **offline repetition benchmark**, pending evaluation on genuinely new participants. This comparison is development-only and does not replace or update the earlier two-person held-out result.

## Phase 7 squat-form benchmark

The [Phase 7 guide](form/README.md) explains the 67 repetition-level features, source annotation checks, nested participant-grouped evaluation, EDA, and the [specific-error dataset audit](dataset_audit/specific_errors.json). Each of the 195 unique Camera17 repetitions is represented once. The positive class is **source-annotated incorrect**, without a named mistake label. All model fitting, imputation, feature selection and setting selection occur within the training people of each outer leave-one-person-out fold. Previous counting holdouts have already been inspected, so these nine folds are exploratory and are **not a fresh external test**.

| Nine-person outer-fold result | Majority dummy | Logistic Regression | Random Forest |
| --- | ---: | ---: | ---: |
| Balanced accuracy | 0.500 | **0.759** | 0.638 |
| Incorrect-class precision / recall / F1 | 0 / 0 / 0 | **0.571 / 0.787 / 0.662** | 0.508 / 0.492 / 0.500 |
| False alarms / missed incorrect reps | 0 / 61 | 36 / 13 | 29 / 31 |

Logistic Regression is the strongest **research baseline** here, but performance varies sharply by person: incorrect-class F1 ranges from 0.10 to 1.00. It falsely flags 18 of person 2's correct reps, showing why pooled numbers alone are inadequate. Feature ablations suggest reliance on hip motion and other potentially view-dependent cues; correlation and permutation importance do not establish a biomechanical cause. [Fitness-AQA](https://github.com/ParitoshParmar/Fitness-AQA) and [EC3D](https://github.com/Jacoo-Zhao/3D-Pose-Based-Feedback-For-Physical-Exercises) are promising named-error sources, but access, license and feature compatibility must be resolved before Phase 8 training. No binary result should be presented as a specific coaching correction.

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

## Files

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

In a future phase, sequences of these features and their availability indicators can become training inputs to custom ML classifiers for specific curl mistakes. Phase 3 now segments and counts repetitions, but has no exercise-quality labels, recordings, or trained Spotter classifiers.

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
