# Squat named-error milestone, 2026-12-10

## Decision

No new depth or back-posture model was enabled in the webcam. The expanded QEVD depth model is genuine and reproducible, but it misses the stated precision and cropped-image targets, has a strong label confound, and is trained on whole clips that do not map reliably to live repetitions. No source establishes a sufficiently clear, independently generalizable back-posture criterion. The existing squat counting, async acquisition, and frozen Full heel-lift model remain in place.

## Sources and acquisition

The [source compatibility map](squat_source_compatibility.md) records exact original annotations, allowed positives and comparators, unknowns, views, units, and grouping. QEVD `shallow` and `90 degrees` are clip annotations; REHAB26 `ERR_SHALLOW_SQUAT` is a staged rehabilitation repetition; ALEX `Hips are lower than knees level (1 point) L` is a different indexed-sample criterion. They are not equivalent binary labels. QEVD `back not straight`, ALEX `Lower back neural (1) L`, Zenodo `Bad Back`, and REHAB26 `ERR_TORSO_TO_SIDE` also differ in definition and observation unit. There is no justified pooled training set or leave-one-source-out score. The [QEVD research license](https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/Dataset-Research-License-Feb-25-2025.pdf) additionally restricts combining its licensed data with third-party data. ALEX's local annotation provenance and dataset training terms remain unverified.

Official [QEVD archive links](https://www.qualcomm.com/developer/software/qevd-dataset/downloads) were used for Parts 1–3. Their three-segment ZIP64 sizes are:

| Part | `.z01` | `.z02` | `.zip` | Central directory |
| --- | ---: | ---: | ---: | ---: |
| 1 | 10,380,902,400 | 10,380,902,400 | 1,264,721,084 | 8,324,339 |
| 2 | 10,380,902,400 | 10,380,902,400 | 2,580,052,219 | 8,302,775 |
| 3 | 10,380,902,400 | 10,380,902,400 | 2,355,595,460 | 8,309,639 |

Byte ranges allowed the directory and selected entries to be fetched without the full archives. The fixed, metadata-only selection has **446 additional standard-squat clips**: 166 shallow candidates, 160 90-degree reference candidates, 80 90-degree back-labeled depth controls, and 40 back-label semantics audit clips. It spans Parts 1/2/3 as 122/148/176 clips. The compressed selection was **113,033,840 bytes**; extracted MP4s total **113,797,146 bytes**. **446/446 passed source ZIP CRC and full video decoding** at recorded 30 FPS. All 446 have cached 15 FPS Tasks Lite pose; 155 predefined clips also have pose extracted from genuinely knee-level cropped pixels, and 30 new-holdout clips have 30 FPS pose caches. Existing 213 downloaded clips were reused. Original videos, caches, and weights stay Git-ignored.

The new evaluation partition was fixed from source metadata before download or model scoring. Twelve anonymized QEVD worker IDs absent from the earlier training selection supply 75 clips: 38 shallow candidates and 37 controls. All 38 shallow holdout clips also carry `back not straight`; 12 controls carry that back tag. Worker IDs are not verified performer identities. A source-tag-only shortcut predicting “shallow” whenever the back tag appears would score **0.76 precision / 1.00 recall** on this holdout, while falsely warning on all 12 back-labeled controls. Thus even a pooled score above 0.75 would not, by itself, establish depth detection.

## Pose, features, and model

The new `qevd-depth-aspect-temporal-v1` representation corrects the earlier QEVD pilot's 2D angle distortion: normalized x is multiplied by frame width/height before geometry. It uses 49 named features: clip quantiles and ranges of hip/knee/torso geometry and visibility, plus timestamped movement progression, bottom timing, dwell, speed and bottom-phase measurements. Missing landmarks stay missing. No frames or timestamps are fabricated. Reduced features exclude knee-angle and ankle/foot-dependent columns. Original pose caches retain normalized/world landmarks, visibility, presence, frame size, timestamp, model hash and missing observations. The previous pilot model and metrics remain historical; they are not silently compared as the same feature contract.

The QEVD-only depth training matrix contains **482 clips: 166 positives and 316 controls across 203 worker IDs**. Five GroupKFold splits kept workers, source clips and their cropped versions together. Imputation, scaling and model fitting were fold-local. The fixed candidates were Dummy, Logistic Regression, Random Forest and XGBoost across full-body, reduced, and reduced-with-real-crop training. Model and configuration selection used development folds only at a fixed 0.5 decision threshold.

| Development candidate | Normal precision | Normal recall | Normal F1 | Cropped development F1 |
| --- | ---: | ---: | ---: | ---: |
| Full-body Logistic | .629 | .747 | .683 | .636 |
| Full-body Forest | .661 | .669 | .665 | .677 |
| Full-body XGBoost | .712 | .536 | .612 | .667 |
| Reduced Logistic | .628 | .753 | .685 | .805 |
| Reduced Forest | .657 | .657 | .657 | .725 |
| Reduced XGBoost | .654 | .524 | .582 | .725 |
| **Reduced + pixel-crop Logistic** | **.659** | **.735** | **.695** | **.840** |
| Reduced + pixel-crop Forest | .648 | .711 | .678 | .763 |
| Reduced + pixel-crop XGBoost | .671 | .590 | .628 | .767 |

The selected reduced, crop-augmented Logistic model was then scored on the new fixed worker-group holdout:

| Input, new holdout | N (positive / control) | Precision | Recall | F1 | Balanced accuracy | AP | TN / FP / FN / TP | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Original video pose | 75 (38 / 37) | .698 | .789 | .741 | .719 | .780 | 24 / 13 / 8 / 30 | 74/75 = 98.7% |
| Actual cropped-image pose | 75 (38 / 37) | .558 | .632 | .593 | .559 | .638 | 18 / 19 / 14 / 24 | 69/75 = 92.0% |
| Cropped-image pose, assessed only | 69 (36 / 33) | .605 | .639 | .622 | .592 | .677 | 18 / 15 / 13 / 23 | 69/75 = 92.0% |

The normal-input false-warning rate is **13/37 = 35.1%**; three of the twelve back-labeled controls were falsely warned. Cropped pixels raise the false-warning rate to **19/37 = 51.4%** before quality abstention. Masking ankle/heel/toe landmarks *after* full-image pose leaves the selected reduced features unchanged, which is why real cropped-image extraction was necessary. Across the twelve holdout worker IDs, five have at least one false warning; recall in mixed-label groups ranges from 0 to 1 with small group counts. Visually inspected examples include a high-score false warning (`00051562`, score about .90) and a missed shallow source clip (`00015868`, score about .04); these were not used for retuning.

The previously evaluated 52-clip official QEVD test subset was kept separate from selection. As a **benchmark, not fresh holdout**, the expanded model scored .625 precision / .667 recall / .645 F1 on it. Historical source-specific results remain [REHAB26 Tasks Full depth](../squat_errors/phase8b6.md) .647/.550 precision/recall and [ALEX criterion Logistic](../squat_errors/phase8b8.md) .920/.757 recording-grouped precision/recall. Their targets, groups and evaluation protocols differ, so these numbers are not cross-source generalization estimates. The Zenodo static `Bad Back` versus `Good` source score is also [exploratory](../static_squats/README.md), with no verified person split or live curvature criterion.

## Rates, views, segmentation, runtime

Thirty new-holdout clips were reprocessed at recorded 30 FPS and evaluated using real observations subsampled to 10, 15, 20 and 30 FPS. Precision/recall were **.643/.600**, **.667/.667**, **.714/.667**, and **.714/.667**, respectively (15 positives and 15 controls at every rate). All 30 met the upper-leg visibility gate at each rate. This is source-clip performance, not a webcam display-FPS measurement.

A 40-clip selected montage and a second manual montage of 20 pose-based narrow-shoulder candidates showed predominantly front/oblique footage; a few candidates were side/oblique references, with no validated side-view shallow cohort. Camera-view-specific error metrics are therefore unavailable. The 40 new `back not straight` semantics-audit clips came from 30 worker IDs; only one supplied posture-specific feedback text, and that text still did not define rounding versus inclination. No back model was trained or enabled.

Replay of the existing **183** QEVD clips through the actual Lite feature extractor and squat tracker yielded completed-rep counts `{0: 71, 1: 59, 2+: 53}`. Replay of the **406** new depth clips yielded `{0: 235, 1: 95, 2+: 76}`; all 446 new clips yielded `{0: 247, 1: 116, 2+: 83}`. Clip annotations cannot be assigned to individual detected reps. No continuous-window ground truth or validated clip-to-rep association exists, so even a better clip classifier could not yet be attached to the completed-rep feedback path.

Fresh offline Tasks Lite extraction processed **33,345 sampled frames** across 446 clips in **933.1 cumulative wall seconds** (35.7 sampled frames/s including decode and per-clip setup, with concurrent crop work). The 155 actual-crop extractions processed 11,630 sampled frames in 345.7 cumulative seconds. On 30 cached holdout clips, trusted model load took about **2 ms** and median cache-read + feature + prediction took **11.8 ms**, of which the classifier prediction took about **1.1 ms**. These are local research measurements, not measured physical webcam latency. In an existing paced recording replay through `CaptureStream`, `PoseDetector`, `LiveSquats` and the frozen heel model, raw acquisition was **28.7 FPS**, 218/230 frames received Lite pose, two reps were counted, and the real heel model returned `source criterion not detected` for rep #1. The new depth model was not executed by or displayed in that webcam path. The owner must perform physical webcam validation after a future qualified integration.

## Reproduction and owner command

From the repository root, with the existing official QEVD labels and worker-ID metadata under ignored `data/raw/qevd/`:

```powershell
.\.venv\Scripts\python.exe -m dataset_audit.qevd_archive --part 1
.\.venv\Scripts\python.exe -m dataset_audit.qevd_archive --part 2
.\.venv\Scripts\python.exe -m dataset_audit.qevd_archive --part 3
.\.venv\Scripts\python.exe -m dataset_audit.qevd_expand --download --jobs 4
.\.venv\Scripts\python.exe -m dataset_audit.qevd_expand_pose
.\.venv\Scripts\python.exe -m dataset_audit.qevd_crop_pose
.\.venv\Scripts\python.exe -m dataset_audit.qevd_holdout_rates extract
.\.venv\Scripts\python.exe -m dataset_audit.qevd_expand_train
.\.venv\Scripts\python.exe -m dataset_audit.qevd_holdout_rates evaluate
.\.venv\Scripts\python.exe -m dataset_audit.qevd_reps --expanded
.\.venv\Scripts\python.exe -m dataset_audit.qevd_expand_infer 00017888
.\.venv\Scripts\python.exe validate_live_squat_replay.py
```

Downloads and pose extraction resume from verified local outputs. Model/report creation refuses to overwrite an existing artifact; use a separately versioned output when rerunning a training protocol. The research inference CLI validates the local model hash, feature order and estimator hash and prints a **clip-level source-label contrast** only.

The existing webcam can be launched with:

```powershell
.\.venv\Scripts\python.exe webcam.py --exercise squat --view side --capture-diagnostics
```

Manual acceptance check for the owner: verify camera capture diagnostics, counting and phase display, reset behavior, and side-view heel assessment when feet and true near-30 FPS capture are available. Depth and back-posture warnings should **not** appear as active predictions in this build. No new physical webcam test occurred in this session.

## Verification and changed code

The full automated suite passed **203 tests** with `.\.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider --basetemp data/processed/qevd/pytest_tmp_multisource`. `.\.venv\Scripts\python.exe -m pip check` found no broken requirements, and `git diff --check` passed. New code is limited to `dataset_audit/qevd_archive.py`, `qevd_expand.py`, `qevd_expand_pose.py`, `qevd_crop_pose.py`, `qevd_common_features.py`, `qevd_expand_train.py`, `qevd_holdout_rates.py`, `qevd_reps.py`, and `qevd_expand_infer.py`, plus the compatibility/report documents and two focused test files. No existing webcam, curl, tracker, or frozen heel-model file changed. No commit or push was made.

## Next concrete requirement

Obtain a fixed, rights-compatible, human-reviewed cohort with explicit shallow **observed / absent / unassessable** judgments across front, oblique and side views; include shallow clips without the QEVD back tag and hold out independent people. Mark valid repetition boundaries or continuous windows if feedback is to be attached to webcam reps. For back posture, define and independently label an observable criterion such as excess torso inclination or visible spinal rounding with a matching camera-view and feature representation. Then retrain from the common Lite stream and validate actual cropped-video and webcam replay performance before enabling either warning.
