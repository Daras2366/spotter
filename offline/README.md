# Phase 5: offline REHAB24-6 squat processing

This pipeline processes original, unmirrored squat video and joins only the source REHAB24-6 annotations. It does not import or modify the curl tracker or live webcam loop, and it does not train a model.

## Source and acquisition

The [official REHAB24-6 record](https://zenodo.org/records/13305826) provides 65 RGB recordings at 30 FPS from orthogonal Camera17 (horizontal) and Camera18 (vertical), packaged in `videos.zip` (2,651,613,914 bytes; listed as 2.7 GB). Camera18 files are named `*-transposed.mp4`. The annotation CSV provides individual squat intervals, participant IDs, camera orientation and binary correctness. The source is CC BY-NC 4.0; the record also limits use to academic/nonprofit noncommercial research and asks users to contact the authors for commercial use. The annotation CSV alone cannot supply image-based pose features.

The archive supports HTTP byte ranges. `archive_sample.py` reads only its 64 KB ZIP directory, then fetches one selected MP4 member and checks its ZIP CRC. `PM_038-Camera17-30fps.mp4` is the smallest Camera17 squat member in the inspected archive (16,303,368 compressed bytes; 16,319,871 extracted bytes); the Camera18 counterpart is 16,548,006 extracted bytes. The code requires a 206 Partial Content response and rejects an unexpected full-archive response.

## Exact PowerShell commands

From the repository root, using the existing Python 3.12 `.venv` and Lite pose model:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m dataset_audit.download_metadata
.\.venv\Scripts\python.exe -m offline.archive_sample
.\.venv\Scripts\python.exe -m offline.archive_sample --video-id PM_038 --camera Camera17
.\.venv\Scripts\python.exe -m offline.archive_sample --video-id PM_038 --camera Camera18
.\.venv\Scripts\python.exe -m offline.archive_sample --video-id PM_118 --camera Camera17
.\.venv\Scripts\python.exe -m offline.process_rehab --video data\raw\rehab24_6\PM_038-Camera17-30fps.mp4 --video-id PM_038 --camera Camera17
.\.venv\Scripts\python.exe -m offline.process_rehab --video data\raw\rehab24_6\PM_038-Camera18-30fps-transposed.mp4 --video-id PM_038 --camera Camera18
.\.venv\Scripts\python.exe -m offline.process_rehab --video data\raw\rehab24_6\PM_118-Camera17-30fps.mp4 --video-id PM_118 --camera Camera17
.\.venv\Scripts\python.exe -m offline.verify_outputs
.\.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider --basetemp=.test_tmp
```

Raw MP4 and annotations remain in ignored `data/raw/rehab24_6/`. Generated files remain in ignored `data/processed/rehab24_6/<video_id>_<camera>/`. To use another approved squat recording, list members with `offline.archive_sample`, then substitute its source ID and extracted filename.

## Output schema and concepts

Each processed view has:

- `frames.csv`: one row per decoded frame, including dataset/video/camera/participant, zero-based frame index, frame-derived source timestamp (`index / 30` rounded to ms), decoder timestamp, strictly increasing inference timestamp, pose status, original rep ID/boundaries/correctness where present, raw features and `valid_*` masks. Labels outside annotated intervals are blank.
- `landmarks.npz`: `normalized` and `world` arrays of shape `(frames,33,4)` in `(x,y,z,visibility)` order; absent values are `NaN`. `normalized_valid` and `world_valid` are `(frames,33)` Boolean masks. `features` and `feature_valid` are `(frames,12)`, with `feature_names` defining column order. `repetition_number` and `correctness` use `-1` only as an explicit absent-ID/label sentinel, never as a feature value.
- `repetitions.json`: source repetition IDs, inclusive boundaries, participant, original binary label, orientation and motion-capture quality flag. The untouched source CSV is authoritative.
- `report.json`: video/model/annotation hashes, software versions, configuration, detection counts and alignment checks.
- Three landmark-overlay PNGs and `features_with_boundaries.png` for visual verification. They derive from licensed source footage and remain Git-ignored.

A **sequence** is a time-ordered series of frames. A **feature matrix** has one row per frame and one column per measurement. Its Boolean missing-value mask has the same shape and tells a later model which entries are usable. `NaN` remains in unavailable measurements; replacing it with zero would invent an angle or movement. MediaPipe gives 33 normalized image landmarks (`x,y` in 0–1) and estimated world landmarks when available. The world values are saved separately and are **not** the dataset's motion-capture ground truth.

All 2D geometry uses `x * image_width, y * image_height` so the image aspect ratio is respected. Image `x` points right and `y` points down; left/right retain anatomical identity. Knee angle is hip–knee–ankle, hip angle is shoulder–hip–knee, and torso inclination is the shoulder-midpoint-to-hip-midpoint axis relative to image up. Angles are degrees in `[0,180]`. `hip_dx`/`hip_dy` are hip-midpoint displacement from the **first valid clip frame**, divided by that frame's torso length in pixels, in torso lengths. The initial displacement is zero by definition, not a quality score. Signed angular velocity is degrees/second from actual timestamp differences; it is missing on the first measurement or after gaps over 500 ms. Visibility threshold is 0.6, and off-image landmarks are invalid for 2D features. These measurements depend on camera view and are not exercise standards or correctness labels.

**Annotation alignment** joins source frame indices to original repetitions. We use inclusive `[first_frame,last_frame]`. In PM_038, 12 neighboring interval pairs have `next.first = previous.last + 1`, supporting that convention; the source text does not explicitly specify zero-based indexing. Both views report 30 FPS and 2,474 decoded frames, and all annotated intervals fit. Overlay and angle plots give visual timing checks. Boundaries never come from the curl tracker. MediaPipe VIDEO timestamps are made strictly increasing if rounding duplicates a millisecond; original frame and decoder timestamps are retained.

**Participant-grouped splits** put all clips, views and future windows from one person in just one split. `splits.py` returns deterministic disjoint participant IDs. Split before overlapping windows, imputation or normalization, otherwise the same person's appearance and movement can leak into both train and test. The current two-participant pilot is too small for a meaningful evaluation split, so no training windows or split files are made. **Training-serving consistency** means a future live model must use the same landmark order, image orientation, feature definitions, units, validity policy and temporal handling as this offline extraction.

## Actual first-sample results and limitations

PM_038 is participant 4, with 20 squat annotations (17 correct, 3 incorrect) across Camera17 front and half-profile orientations. Camera18 is orthogonal. Both MP4s decode to 2,474 frames at 30 FPS. Each yielded a MediaPipe pose on all 2,474 frames and covered all 1,743 annotated frames with zero missing annotated frames. This is a **detection rate**, not evidence that every joint is accurate. Camera17's knee/hip features were available on all frames. Camera18's right knee and hip angles were available on about 52.7% of frames overall (50.5% of annotated frames), despite 100% pose detection. A visual check of saved overlays shows a skeleton on the subject; numerical joint accuracy against source mocap remains untested.

This one-participant, two-view sample cannot establish generalization or model performance. Source correctness is binary and cannot be turned into named mistake labels. Orientation changes within PM_038, so it is joined per repetition rather than assumed constant per video. Sequential decoded frame order is assumed to match source frame numbering; codecs that silently duplicate/drop frames require more inspection.

A second small Camera17 sample, PM_118, comes from participant 9 and has 23 source repetitions (18 correct, 5 incorrect). It decoded to 2,463 frames at 30 FPS, with poses on all frames and all 1,751 annotated frames covered. The independent clip starts with missing angular velocity and zero clip-relative hip displacement, confirming that its temporal state did not carry over from PM_038. Across both participants, the three processed files remain too small for a credible trained-model evaluation or held-out test result.

## Recommended Phase 6 gate and plan

Acquire and audit squat videos from the remaining annotated participants under the source license, then freeze a participant-grouped train/validation/test split with every camera view of a recording in the same group. Inspect pose coverage and class balance by split. Derive a causal completion-event target from each **source** `last_frame`, and optionally an active-repetition target from its interval. Keep idle and transition frames as negatives. Train a small causal rolling-feature baseline before considering a temporal neural model; fit normalization/imputation on training participants only and retain masks. Tune event probability and separation on validation subjects, then report count MAE, exact count accuracy, event precision/recall/F1 with a stated timing tolerance, and false events per idle minute on untouched test subjects. The existing curl state machine cannot serve as a squat baseline without changing its exercise logic; preserve it as a separate curl experiment. Do not infer specific squat mistakes from REHAB24-6's binary label.
