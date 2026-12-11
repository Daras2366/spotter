# Squat reliability audit and evaluation (2026-12-11)

This report separates **source-dataset performance** from **webcam performance**. No independently labeled webcam squat recordings were available in this workspace. The source labels and model predictions are not substitutes for independent webcam form labels. The saved models and their training thresholds were not changed.

## Pipeline audit

| Stage | Training or research contract | Web runtime | Finding |
| --- | --- | --- | --- |
| Pose and rep count | MediaPipe's 33 landmark indices; causal knee-angle state machine in `SquatTracker` | BGR JPEG is decoded, converted to RGB, then Pose Landmarker Lite VIDEO mode. The browser aims for 15 sampled frames/s. | Same tracker and landmark indices as local webcam path. Rep count requires standing, a 40° knee-angle drop, reversal, and recovery. A 500 ms valid-angle gap aborts an active attempt. It can count with one visible knee. These are geometry rules, not a trained rep model. |
| ALEX depth | 16 ordered ALEX lateral xyz poses per source repetition; recording-grouped development folds. Source pose provenance and participant identities are unverified. | 8–15 distinct poses use the saved fast classifier; 16+ poses are sampled uniformly to 16. The exact selected feature names and artifact hashes are checked at startup. Invalid landmarks become missing/zero before the shared ALEX feature function. | Feature order and 33-index convention match. Sampling and pose estimation do **not** match the source: live uses Lite VIDEO, JPEG, and a tracker-delimited interval. ALEX source has no visibility channel. On the sampled REHAB26 clip, the left-side ALEX validity ratios were 0 for all three live reps versus 1 in the ALEX source arrays. The source-aspect mapping is explicit in `update_rep`, but it cannot remove perspective or source-pose differences. |
| Zenodo back and heel | Pose Landmarker Lite IMAGE mode on source stills, resized to at most 1024 pixels; aspect-corrected 118-column static feature vector; 0.6 landmark visibility gate. | Lite VIDEO mode on up-to-640×480 JPEGs. It calls the **same** `valid_image_landmarks` and `static_features` functions, and validates exact feature order and artifact hashes. A five-score median smooths back and heel; heel adds three-observation hysteresis. | Feature ordering, normalization, and missing-value encoding match. IMAGE versus VIDEO tracking, resolution, JPEG encoding, pose visibility, subject/camera distribution, and image versus moving-pose labels differ. Back labels do not establish whether the model sees spinal posture rather than ordinary torso inclination. |
| REHAB26 research | Tasks Full VIDEO poses, 30 FPS source intervals, 64-point temporal resampling, 96 ordered summary features, participant-held-out folds. | Not called by the browser runtime. | No legitimate direct comparison with live Lite static heel scores: model, feature unit, label, and capture cadence differ. Prior matched-source pose regeneration changed heel decisions on 4/121 observations; a separate Lite comparison changed heel decisions on 10/15 reps. |
| QEVD research | Tasks Lite clip-level depth pilot, worker-grouped development and untouched official test. Clip-level shallow labels, often front or oblique; no verified per-rep labels. | Not called by the browser runtime. | No QEVD heel model exists here. The QEVD depth model is incompatible with ALEX's per-rep hips-below-knees target and was correctly kept offline. Back tags did not distinguish rounded posture from forward lean, so no QEVD back classifier was promoted. |
| Mirrored preview | Camera pixels in inference coordinates. | CSS flips one display layer containing video and skeleton. Canvas capture calls `drawImage(video, ...)` without a transform, before JPEG transport. | Display mirroring does not alter inference pixels or anatomical landmark indices. Existing frontend mirror tests cover the shared display layer. |

The source model reports contain no webcam feature-distribution benchmark. `backend.feature_drift` now compares replayed feature values with local ALEX and Zenodo source distributions **descriptively**. On the bundled REHAB26 camera sample, 3/3 left knee and left hip-to-knee validity ratios fell outside ALEX's source 5th–95th percentile range; the right-side ratios did not. Of 175 replay frames, the static feature vector was available on 45% because the remaining frames were idle or failed the moving-view gates. Among eligible frames, 60% of torso-inclination values and 56% of right-knee-angle values were outside their Zenodo source 5th–95th percentile ranges. These are measurements on one research camera clip, **not a webcam generalization estimate**.

## Baseline versus current evidence

Each row has a different label, unit, split, and source. Do not rank models across rows.

| Existing model and evaluation | Precision | Recall | F1 | Confusion TN/FP/FN/TP | Coverage or support |
| --- | ---: | ---: | ---: | --- | --- |
| ALEX depth Logistic, recording-grouped out-of-fold, source criterion failure | 0.920 | 0.757 | 0.831 | 34 / 16 / 59 / 184 | 293/295 source rows eligible; 59 recording pairs, unknown people |
| ALEX bottom-frame 2D hip/knee geometry, no fitted parameters, **same 293 rows** | 0.870 | 0.716 | 0.786 | 24 / 26 / 69 / 174 | 293/293 model-evaluated rows geometrically assessable |
| Zenodo back XGBoost, held-out similarity groups of still images | 1.000 | 0.978 | 0.989 | 306 / 0 / 6 / 268 | 580 eligible test images in three similarity groups; groups are not verified people |
| Zenodo heel XGBoost, held-out similarity groups of still images | 0.852 | 0.956 | 0.901 | 253 / 53 / 14 / 306 | 626 eligible test images in three similarity groups |
| REHAB26 Full depth XGBoost, participant-held-out source-class contrast | 0.647 | 0.550 | 0.595 | 95 / 6 / 9 / 11 | 121 selected observations, five participants |
| REHAB26 Full heel forest, participant-held-out source-class contrast | 0.864 | 0.950 | 0.905 | 98 / 3 / 1 / 19 | Same 121 selected observations |
| QEVD Lite depth Logistic, official clip-level test | 0.632 | 0.800 | 0.706 | 30 / 7 / 3 / 12 | 52 selected clips; worker ID is not verified performer identity |

The new replay used source frames 0–349 of `ex6_Vasil_cam3.mp4`, sampled at 15 FPS through the FastAPI JPEG decoder and runtime. It processed 175 frames, detected three reps, and matched all three **source-annotated boundaries** within 400 ms. Single-recording rep-count MAE was 0. Mean/p95 processing latency was 22.30/26.29 ms on this host. This clip is an existing research video, not a labeled webcam benchmark. Its source `CORRECT` class is not an independent negative label for ALEX depth, back posture, or heel lift, so form precision/recall/F1 and assessment coverage are **not available**. The evaluated form confusion matrices contain zero assessable examples. The saved static heel model flagged all three movement windows, while the previously saved Full video-model report said no heel criterion was detected in each; neither is treated as ground truth. A simple 2D bottom geometry rule also disagreed with ALEX's depth decision on all three, which illustrates why camera perspective and exact label definition need review.

On the same 293 ALEX source rows, the trained Logistic model outperformed the no-training bottom-frame geometry baseline (F1 0.831 versus 0.786). This supports keeping the current model for its **source criterion**, but does not establish webcam accuracy or justify changing the live threshold.

**Current improvement:** The live backend now suppresses a held standing-pose prediction from becoming a fresh warning or raw score. Heel assessment independently abstains when the required heel and toe are cropped, separated by fewer than six pixels, or within four pixels of the image edge; back assessment can continue. Depth assessment abstains if hips and knees are missing at the lowest observed position, while retaining the computed feature vector for diagnostics. The existing smoothing, rep tracker, model artifacts, and thresholds remain intact. Regression tests cover these gates. There is **no measured post-change form-accuracy gain**; a labeled webcam set is required to compare baseline and changed gates. The REHAB sample still receives three possible heel warnings, so the original heel disagreement remains unresolved.

## Record and annotate a small webcam evaluation set

1. Record original, unmirrored 30 FPS MP4s with the camera fixed and the whole body in view. Keep the raw clip and note camera model, resolution, lighting, distance, and side orientation. Record multiple people and camera positions; include deep, shallow, slow, fast, paused, consecutive, unrelated movements, cropped feet, view changes, and tracking interruptions. Include clips with no squats. Keep participants and recordings as separate grouping keys in a private manifest.
2. Before viewing predictions, mark every physical attempt's start and end in milliseconds. Copy [webcam_annotation_template.csv](webcam_annotation_template.csv). Use `attempt=complete|partial|ambiguous`. Label depth, back, and heel independently as `detected|not_detected|ambiguous|unassessable`. “Not detected” requires enough visible evidence; unknown motion is not a negative. For a no-attempt clip, leave only the CSV header. Have a second reviewer resolve disagreements, especially back rounding versus natural lean and heel contact visibility.
3. Freeze a participant-grouped test set before selecting gates or thresholds. Use other participants for development; keep all views and repetitions from one person together. If identities cannot be verified, group by recording and state that limitation. Do not tune on the held-out test set. Existing source metrics above do not constitute a webcam baseline.
4. Run the same recording through baseline and candidate runtime revisions at the same sample rate. Preserve raw outputs, code revision, annotation revision, and matching tolerance. Evaluate precision, recall, F1, confusion, coverage and count MAE by participant and camera condition, as well as pooled results. The evaluator excludes ambiguous and unassessable labels from form accuracy and reports abstention coverage separately.

The replay stores **predictions**, raw uncalibrated scores, features, quality states and abstention reasons in `frames.jsonl` and `reps.jsonl`. It does not create labels. Use a private or ignored output directory for participant videos and derived records.

## Exact commands

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m backend.webcam_replay --video "data\raw\rehab26_viewangles\rgb_sample\ex6_Vasil_cam3.mp4" --output "reports\webcam_replay\rehab26_cam3_first350" --sample-fps 15 --max-frames 350
.\.venv\Scripts\python.exe -m backend.source_rehab_boundaries --source "data\raw\rehab26_viewangles\Segmentation.csv" --video-id ex6_Vasil --orientation 0 --fps 30 --max-source-frames 350 --output "reports\webcam_replay\rehab26_cam3_first350\annotations_source_boundaries.csv"
.\.venv\Scripts\python.exe -m backend.webcam_evaluate --replay-dir "reports\webcam_replay\rehab26_cam3_first350" --annotations "reports\webcam_replay\rehab26_cam3_first350\annotations_source_boundaries.csv" --output "reports\webcam_replay\rehab26_cam3_first350\evaluation_source_boundaries.json"
.\.venv\Scripts\python.exe -m backend.feature_drift --replay-dir "reports\webcam_replay\rehab26_cam3_first350" --output "reports\webcam_replay\rehab26_cam3_first350\feature_drift.json"
.\.venv\Scripts\python.exe -m backend.source_geometry_baseline --output "reports\webcam_replay\alex_geometry_baseline.json"
.\.venv\Scripts\python.exe -m backend.webcam_evaluate --replay-dir "reports\webcam_replay\my_clip" --annotations "data\annotations\my_clip.csv" --output "reports\webcam_replay\my_clip\evaluation.json"
.\.venv\Scripts\python.exe -m backend.replay_check "data\raw\rehab26_viewangles\rgb_sample\ex6_Vasil_cam3.mp4" --max-frames 180 --stride 2
.\.venv\Scripts\python.exe -m pytest tests\test_experimental_squat.py tests\test_webcam_replay.py tests\test_backend_api.py tests\test_live_squats.py -q -p no:cacheprovider
```

For manual webcam testing, in two terminals:

```powershell
# Terminal 1, repository root
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
# Terminal 2, repository root
Set-Location frontend
npm run dev
```

Open `http://localhost:5173/live-session`. Test both side orientations, the mirror toggle, a clear squat, missing feet, a front turn, a pause at the bottom, and a mid-rep tracking interruption. Confirm that uncertain assessments show “unable to assess” and produce no new voice warning. Record the session separately before treating any observed result as accuracy evidence.

## Remaining limits and data needed

- Three source reps cannot estimate webcam error rates, subgroup reliability, or false-positive cost. Obtain independent per-rep labels from new participants and cameras before changing model thresholds or retraining.
- The Zenodo back class may encode torso inclination, pose/camera identity, or source-specific visual shortcuts. Two-dimensional landmarks do not directly measure spinal curvature. Independent side-view posture labels and a clear operational definition are needed before claiming that this detects improper back posture.
- Heel-contact inference from still-image pose coordinates is fragile to floor angle, shoes, occlusion, and Lite versus Full landmark drift. The three-rep source disagreement remains. QEVD provides no comparable heel model in this workspace. A reviewed heel-contact video set is needed.
- ALEX's source pose arrays lack visibility and exact pose-estimator provenance. Live left-side landmarks were entirely missing on the sampled clip. Bottom-position geometry is perspective-sensitive; new labels should include camera angle and whether hip/knee height is actually assessable.
- Rep tests cover synthetic slow, fast, paused, consecutive, shallow, and interrupted sequences, but a participant-grouped webcam count benchmark with unrelated movement and zero-rep clips is still needed.
