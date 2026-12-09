# Phase 8B.4: temporal source contrasts and local video research test

This phase uses the existing REHAB26-ViewAngles v1 prepared repetitions. Its [source record](https://zenodo.org/records/23018128) specifies CC BY-NC 4.0 and noncommercial research use. All model weights, source data, predictions and participant-level reports remain local under Git-ignored `data/` and `reports/`. No live Spotter code was changed.

## Controlled temporal experiment

The Phase 8B.2 gate selects the **same 121 nominal side observations per contrast**, with 20 source-instructed positives and 101 `CORRECT` comparators from five participants. The four new prediction CSVs were checked against their matching classical baseline CSVs: physical repetition IDs and cameras match row for row. Unrelated source instruction classes stay excluded. Heel-to-toe and foot-angle channels were already present in the `(1662,64,19)` temporal features, so no source arrays were regenerated. Depth uses nine named channels plus nine validity channels (`64 x 18` input); heel uses seven plus seven (`64 x 14`). Each fold's observed-value medians and scales are fitted on training participants only. A mask channel distinguishes an imputed value from a measured one.

The fixed small GRU has 16 hidden units; the TCN has three 16-channel convolutions. Both use weighted binary cross-entropy, seed 42 and at most 20 epochs. For each outer leave-one-participant-out fold, one of the four development people is used for early stopping and threshold selection on a predeclared 0.25–0.75 grid. A fresh model then fits all four development people for the selected epoch count and predicts the fifth once. This is full-repetition, **noncausal** input. Only five staged participants and about four target positives per person make the validation choice fragile. No broad search or post-test tuning was run.

| Source contrast and model | Positive precision | Recall | F1 | Balanced accuracy | AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Depth, existing XGBoost | 0.593 | 0.800 | **0.681** | 0.846 | 0.753 |
| Depth, GRU | 0.168 | 0.950 | 0.286 | 0.510 | 0.222 |
| Depth, TCN | 0.356 | 0.800 | 0.492 | 0.756 | 0.743 |
| Heel, existing Random Forest | 0.818 | 0.900 | **0.857** | 0.930 | 0.958 |
| Heel, GRU | 0.172 | 0.750 | 0.280 | 0.519 | 0.218 |
| Heel, TCN | 0.447 | 0.850 | 0.586 | 0.821 | 0.674 |

The matched outer-person F1 values below use anonymized fold order; they are descriptive, not independent confidence bounds.

| Person fold | Depth XGBoost | Depth TCN | Heel Forest | Heel TCN |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.533 | 0.471 | 1.000 | 0.667 |
| 2 | 0.667 | 0.857 | 1.000 | 0.857 |
| 3 | 0.667 | 0.286 | 0.857 | 0.667 |
| 4 | 0.857 | 0.400 | 0.727 | 0.320 |
| 5 | 0.857 | 1.000 | 0.750 | 1.000 |

GRU generated many false positives: 94/101 depth controls and 72/101 heel controls. TCN still flagged 29/101 depth and 21/101 heel controls. Per-person predictions, scores, settings, thresholds and model hashes are in ignored `reports/phase8b4/{target}_{gru,tcn}.json` and CSV files. These are source-class contrasts, **not independently adjudicated present/absent mistakes**. The simpler classical models remain the research choice.

## Frozen research artifacts and video test

`python -m squat_errors.freeze_research` refits a dedicated depth XGBoost and heel Random Forest on all **121 eligible source observations each**. It does not reuse an arbitrary outer-fold checkpoint. The depth threshold **0.75** and heel threshold **0.55** were selected from the existing participant-held-out development predictions before any external labels. This reuses already inspected source evidence; it is not an unbiased threshold estimate. The ignored manifests in `data/models/phase8b4/frozen_*.json` record source target, license, feature order, 30 FPS source convention, model type, view, quality policy, threshold and artifact SHA-256. Joblib files should be loaded only from this trusted local run.

`squat_errors.video_test` accepts a **manually bounded 30 FPS side-view** squat video. It resets the Pose Lite tracker per repetition, preserves original decoded frame indices, extracts the exact Phase 8B.2 summary columns, applies the same 64-step quality gate, and reports separate depth and heel *source-category* scores. Missing hip/knee or ankle/heel/toe evidence and unsupported views return `unable_to_assess`. The score is uncalibrated. Rep boundaries are supplied independently; this tests form classification separately from automatic counting. The static Zenodo model is excluded because its image-level category and feature contract are different.

Copy the header-only [annotation template](external_annotations_template.csv) into a private ignored directory and enter `participant_id,video_id,camera_view,start_s,end_s,depth,heel_lift,reviewer,notes`. Use `present`, `absent` or `unknown` for independently reviewed depth and heel fields. `video_id` must equal the video filename stem; `camera_view` must equal `side`. Times are seconds, with `[start_s,end_s)` boundaries. Keep reviewer labels separate from predictions. Record with consent, a fixed level side camera, whole body and both feet visible, and 30 FPS; do not stage painful or unsafe errors. For example:

```powershell
Copy-Item squat_errors/external_annotations_template.csv reports/phase8b4/my_reps.csv
# Fill the copied CSV with reviewed rep intervals; keep it private.
.\.venv\Scripts\python.exe -m squat_errors.video_test --video "C:\path\to\my_squats.mp4" --view side --reps reports/phase8b4/my_reps.csv --output reports/phase8b4/my_predictions.json
```

The CLI was smoke-tested on the existing licensed local REHAB26 clip using one supplied source-correct interval: depth returned `CORRECT`, while the heel model returned `ERR_LIFTED_HEELS`. This is a compatibility test, **not** independent external validation; there are no new independently reviewed local videos to evaluate.

## Pose Full versus Pose Lite compatibility

The already acquired `ex6_Vasil_cam3.mp4` is 1080×1920 at 30 FPS. Source pose row *i* was paired with decoded video frame *i* in one `CORRECT`, one shallow and one lifted-heels repetition (64, 55 and 79 frames). Body-joint paired median distances between source Pose Full and Spotter Tasks Lite were **14.04, 11.21 and 13.94 pixels**. The right-knee angle differed by median **4.18–4.57 degrees** on paired valid frames; heel-to-toe measurements differed by approximately **0.11–0.30 foot lengths**. One side's knee feature had no jointly valid frames in these examples, so the models rely on other inputs and imputation. The saved feature order and source row/frame alignment were checked; pixel/feature parity between different pose estimators is not expected.

Recomputing the original Pose Full summary features from those aligned source rows matched the prepared feature table exactly (maximum absolute difference **0.0** across finite checked columns). On the sampled source-correct repetition, the heel model score changed from **0.015 with source Full** to **0.939 with Lite**, changing the category from `CORRECT` to `ERR_LIFTED_HEELS`. On the sampled shallow repetition, the depth model changed from **0.908** to **0.266**, changing from `ERR_SHALLOW_SQUAT` to `CORRECT`. The sampled lifted-heels repetition stayed positive (0.995 versus 0.993). Three handpicked source repetitions cannot estimate a transfer error rate, but these flips are enough to **block coaching claims or live integration** of the frozen models. The full local comparison is in ignored `reports/phase8b4/pose_compat.json`.

## Reproduce

The licensed prepared REHAB26 data and local source RGB sample must already exist. These commands do not regenerate or retrain historical Phase 8B.1–8B.3 artifacts:

```powershell
.\.venv\Scripts\python.exe -m squat_errors.temporal insufficient_depth gru
.\.venv\Scripts\python.exe -m squat_errors.temporal insufficient_depth tcn
.\.venv\Scripts\python.exe -m squat_errors.temporal heel_lift gru
.\.venv\Scripts\python.exe -m squat_errors.temporal heel_lift tcn
.\.venv\Scripts\python.exe -m squat_errors.freeze_research
.\.venv\Scripts\python.exe -m squat_errors.pose_compat
.\.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider --basetemp=.test_tmp
.\.venv\Scripts\python.exe -m pip check
git diff --check
```

**Next:** collect consented, independently reviewed side-view repetitions from new people, then measure coverage, false positives and participant-level performance with the frozen contracts. Resolve Pose Full/Lite feature drift before deciding whether a research model is usable in a later application phase. No new temporal architecture is justified by these five-person results.
