# Phase 8B.6: consistent Tasks Full pose research

This phase keeps the historical REHAB26 source-pose classifiers and their results intact. It rebuilds only the two side-view source-class contrasts using **MediaPipe Tasks Pose Landmarker Full** in both training extraction and offline video testing. These are exploratory instructed-class models, not independently reviewed error detectors or coaching models. REHAB26 media and derived models are licensed **CC BY-NC 4.0** for noncommercial research and remain in ignored `data/` and `reports/`.

## Reproducible path

The acquisition command addresses only the nine approved ZIP members listed in [Phase 8B.5](phase8b5.md). It verifies official member sizes and ZIP CRCs, resumes stored MP4 transfers, and reuses the previously acquired tenth clip. The annotation file and historical pose arrays are not modified.

```powershell
.\.venv\Scripts\python.exe -m squat_errors.acquire_tasks_full_rgb
.\.venv\Scripts\python.exe -m squat_errors.tasks_full_data
.\.venv\Scripts\python.exe -m squat_errors.tasks_full_data --build
.\.venv\Scripts\python.exe -m squat_errors.tasks_full_experiment
.\.venv\Scripts\python.exe -m squat_errors.tasks_full_analysis
```

`tasks_full_data` checkpoints each annotated repetition under `data/processed/rehab26_tasks_full_v1/pose_chunks/`. Rerun it to resume. Its `--video ex6_Vasil_cam3` option processes just one of the ten approved recordings. Source repetition endpoints retain the original **provisional inclusive** interpretation. Each repetition resets `PoseDetector`, as does `video_test.capture_rep`; CPU VIDEO timestamps use decoded frame index and measured FPS. Geometry uses width/height aspect correction, visibility threshold 0.6, the unchanged 19 frame features, 64-sample temporal resampling, and the original 96-column summary order. Missing values remain NaN with masks until median imputation inside each training fold.

The depth XGBoost and heel Random Forest keep their Phase 8B.2 fixed hyperparameters. Five participant-held-out folds keep both camera views and every physical repetition from one person together. Outer-fold predictions use the classifier's default 0.5 decision threshold. The separate frozen research models fit all eligible observations and select their deployment threshold from the exploratory out-of-fold predictions; that threshold has no independent test estimate. Other instructed source classes are **unknown** for each target and are excluded, never treated as independently reviewed negatives.

## Test a personally recorded side-view squat clip

Use a 30 FPS recording and manually mark each repetition interval before viewing predictions. Copy the [CSV template](external_annotations_template.csv), replace its example data, and set `video_id` to the file stem and `camera_view` to `side`. Run:

```powershell
.\.venv\Scripts\python.exe -m squat_errors.video_test --video "C:\path\to\my_squats.mp4" --view side --reps "C:\path\to\my_squats_reps.csv" --pose-estimator tasks_full --model-set tasks_full_v1 --output "reports\my_squats_tasks_full.json"
```

The CLI abstains when required pose features are unavailable. It accepts supplied repetition boundaries; it does not segment or count new squats. Its source-class scores are uncalibrated research contrasts and should not be used as personal exercise advice. The webcam curl prototype continues to use Lite and is unchanged.

## Verified results

The nine newly acquired official files total **1,705,607,628 bytes**; the tenth was reused. All ten are 1080×1920 at 30 FPS. ZIP CRC and size checks passed. Tasks Full produced 141 resumable annotated-repetition checkpoints across **five participants, 141 physical repetitions and 10,626 annotated frames**. Pose detection succeeded on all annotated frames. Mean valid 2D landmark fraction was **0.806** in the source poses and **0.799** after regeneration. The paired joint median distance was **0.00341 image heights** (about 6.5 pixels); individual camera medians ranged from 0.00253 to 0.00764 image heights. A direct one-rep video-CLI smoke test reproduced the cached pose scores exactly for both models (absolute score difference 0).

The source landmark arrays are shorter than the MP4s in seven recordings by **1–381 frames**; three lengths match. Every annotated interval was within the decoded recording and yielded its expected frame count. Source-row-to-video-frame alignment remains based on the source's published frame-index convention and the paired joint comparison; the reason for trailing length differences is unverified. The preserved annotation hash is `2b431fca60d0f722f47cb5de5844e5ff26203d6881a1cae4991cf79deb40e1e3`.

Both old and new models used the **same 121 matched observations per contrast**: 101 source-correct and 20 target-instructed. All 121 passed the unchanged quality gate; the 20 other instructed-class observations were excluded as unknown for that target. Outer-fold predictions use 0.5, and all five people have a held-out fold. The frozen local models have separate development-selected thresholds of **0.25 depth** and **0.55 heel**; no external score is claimed at those thresholds.

| Participant-held-out, matched source observations | Source pose + original model | Tasks Full pose + retrained model |
| --- | ---: | ---: |
| Depth precision / recall / positive F1 | 0.593 / 0.800 / **0.681** | 0.647 / 0.550 / **0.595** |
| Depth balanced accuracy / average precision / false-positive rate | 0.846 / 0.753 / 0.109 | 0.745 / 0.681 / 0.059 |
| Heel precision / recall / positive F1 | 0.818 / 0.900 / **0.857** | 0.864 / 0.950 / **0.905** |
| Heel balanced accuracy / average precision / false-positive rate | 0.930 / 0.958 / 0.040 | 0.960 / 0.939 / 0.030 |

Depth changed 12 of 121 class predictions; heel changed 4. Depth's largest fold failure missed **all four** shallow source examples for one participant (fold positive F1 0; its source-pose fold F1 was 0.857). The other Tasks Full depth folds scored 0.400–0.727 positive F1; heel's weakest fold scored 0.727. Full per-fold metrics and prediction rows remain local in ignored `reports/phase8b6/`.

Feature drift persists despite consistent training and inference. Compared with source summaries, matched minimum hip angles shifted by median **1.5–2.0°**, hip-drop range by **0.016 torso lengths**, and right-knee velocity maximum by **18.8°/s**; knee-velocity range shifts reached roughly **30°/s**. Overall left-knee validity fell from 0.684 to 0.660 and left heel/toe validity from 0.930 to 0.910; right-knee validity rose from 0.669 to 0.687. One missed shallow example in the failing fold lost its already sparse right-knee trajectory entirely. The frozen depth tree assigns substantial importance to minimum hip angles, right hip-to-knee position and right-knee velocity, so these shifts and missing values are plausible contributors; this audit does **not** establish a causal reason for the fold failure. We did not tune thresholds or search architectures to repair it.

Training and offline inference share `capture_rep`, `derive`, `resample` and `_summary_row`, and the saved model contract enforces Tasks Full plus the ordered summary features. The models remain small, exploratory **source-instruction contrasts**. Source `CORRECT` is a control class, not an independently reviewed absence label for each named mistake; five people and one staged dataset cannot establish coaching readiness or real-world generalization. The live curl application is unchanged.
