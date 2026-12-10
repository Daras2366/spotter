# QEVD standard-squat depth pilot (2026-12-10)

This is a research-only clip-label experiment. It does not authorize live named-error feedback. Source videos, pose caches, and the fitted model remain under Git-ignored `data/`.

## Source and acquisition

- [Official downloads](https://www.qualcomm.com/developer/software/qevd-dataset/downloads), [download guide](https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/QSC-QEVD-FIT-COACH-Dataset-Download-Instructions.pdf), and [research license](https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/Dataset-Research-License-Feb-25-2025.pdf). Source use is restricted by that license; do not redistribute the clips or use them commercially.
- The existing local `fine_grained_labels_with_worker_ids.json` supplied worker IDs. Its external acquisition provenance was not established in this run. Worker IDs are **not verified performer identities**.
- Part 4 is a three-segment ZIP64 archive of 10,380,902,400 + 10,380,902,400 + 1,445,999,159 bytes. Byte-range requests were honored. The code fetched a 64 KiB tail, a 7,672,049-byte directory, the official label JSON, then only selected MP4 entries. Each video was checked against the ZIP CRC and fully decoded. No full archive download was needed.
- FIT-COACH feedback was similarly fetched from its 4,248,696,948-byte ZIP using its directory tail and one metadata entry. It contains clip feedback, which often includes generic praise even for labeled errors; it is not independent ground truth.
- 4,308 standard-squat metadata rows: 4,093 official train, 215 official test. The manifest retains exact labels, descriptive labels, feedback, worker ID, and download/decode status. Of these, 183 initial pilot clips and 30 confounding-control clips were downloaded; **213/213 decoded**, totaling **58,049,051 bytes** extracted. A final label audit excluded three `hold` controls after acquisition, leaving **210 selected standard-squat clips**: 158 train and 52 official test. The separate official test was not used to fit or select the model.

## Label eligibility and visual audit

| Depth metadata category | Clips | Interpretation |
|---|---:|---|
| Candidate shallow positive | 219 | Shallow tag with no contradictory depth tag; visual review still required |
| Candidate reference | 1,099 | Both “no obvious issue” and “90 degrees” without back-error tag |
| Contradictory | 533 | Shallow overlaps with “no obvious issue,” “90 degrees,” or “over 90 degrees” |
| Ambiguous | 1,155 | Depth not established by the retained labels |
| Excluded ambiguity/variant | 1,302 | Includes “insufficient,” “not visible,” plie and hold |

For the separate back label, metadata alone yields 417 candidate positives, 1,307 candidate references, 1,282 ambiguous clips and 1,302 excluded clips. These are annotation eligibility counts, not visually verified examples of a specific spinal or torso criterion.

The model also uses 90-degree clips with a back-error tag and no shallow tag as depth controls. This directly probes confounding: 36/38 selected shallow training clips also have “back not straight”; 43/113 depth negatives have that tag after adding controls. The official test has 14/15 shallow positives and 7/37 negatives with the back tag. The back label does not define spinal rounding versus torso inclination. Sampled videos are often front or oblique, so curvature and exact depth can be visually ambiguous. The feedback strings do not resolve this. No back-posture classifier was trained.

Selected clips visually show squatting, but the source labels attach to clips, not verified individual repetitions. A manual contact sheet of one estimated bottom frame from each of the 40 pose-comparison clips showed front or oblique views and no clearly lateral view. This is a frame-level visual audit, not a full-sequence camera-view annotation. Eleven initial misclassification frames were also reviewed; there is no complete per-clip view or rep audit. The cached pose therefore carries no verified side-view eligibility. No clip label was converted to per-repetition ground truth.

## Pose and model evidence

Forty identical clips were processed at 15 sampled frames/s by Tasks Lite and Full. Mean any-side visibility fraction for hips and knees was 0.992 Lite versus 0.994 Full, ankles 0.984 versus 0.987, heels 0.959 versus 0.958. Median absolute Lite/Full differences across those clips were 3.55° for the 90th-percentile knee flexion feature, 3.38° for hip flexion, and 0.054 torso lengths for relative hip/knee height. Fresh offline wall throughput including decode and model setup was **45.6 sampled frames/s Lite** versus **29.0 Full**. These are offline measurements, not webcam display FPS. Lite was selected for the pilot because Full added little measured coverage at a substantial CPU cost; downstream Full classifier performance was not evaluated.

The depth feature vector contains timestamped per-clip quantiles and ranges of knee and hip flexion, relative hip/knee height, hip displacement, thigh and torso angle, visibility, observed duration and validity fractions. Raw landmark caches retain source frame indices, timestamps, normalized and world coordinates, visibility and presence, model hash, dimensions, source FPS and missing observations. There is no interpolation or fabricated observation. `crop_feet` marks ankles, heels and toes missing before feature computation.

The strict depth experiment has **38 positive and 113 negative training clips from 89 worker IDs** (22 positive worker IDs); the official test has **15 positive and 37 negative clips from 16 worker IDs** (5 positive worker IDs). Five-fold grouped development selected logistic regression over a random forest at a fixed 0.5 threshold. Imputation, scaling, and fitting occurred inside each training fold. The dummy prior baseline had zero positive recall. The three `hold` variants were discovered during final label audit; a corrected model was refit with the same candidate algorithms and fixed threshold. The pre-correction output is retained only as an invalidated local backup.

| Evaluation | Precision | Recall | F1 | Balanced accuracy | AP | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---|
| Grouped development, logistic | 0.481 | 0.658 | 0.556 | 0.709 | 0.542 | 86 / 27 / 13 / 25 |
| Official test, corrected eligibility | 0.632 | 0.800 | 0.706 | 0.805 | 0.727 | 30 / 7 / 3 / 12 |
| Official test with feet removed | 0.750 | 0.200 | 0.316 | 0.586 | 0.726 | 36 / 1 / 12 / 3 |
| Feet-hidden grouped development, logistic | 0.471 | 0.632 | 0.539 | 0.696 | 0.501 | 86 / 27 / 14 / 24 |

On the corrected official test, 7/37 depth controls received false warnings across 6/14 worker IDs that had negative examples. Recall across the five worker IDs with positives was 0.667, 0.667, 0.857, 1.0 and 1.0, with small and uneven per-worker support. The initial 11 misclassified source frames were reviewed at the estimated lowest hip point; one was then excluded because its source label includes `hold`. Front/oblique views and source-label ambiguity are material limitations; this review was diagnostic, not a retuning step. The positive test examples span only five worker IDs, so the pooled result has narrow group support.

The 40-clip training subset was reprocessed from 30 FPS source videos and subsampled to 10, 15, 20 and 30 FPS using actual decoded frames. Relative to 30 FPS, research-model decision changes were 1, 1, 1 and 0 respectively; median absolute score shifts were 0.0163, 0.0074, 0.0057 and 0. The clip-level predictor itself is fast, but this rate comparison is a stability probe on training clips, not held-out accuracy or a webcam benchmark.

Historical [REHAB26](phase8b2.md) shallow examples were staged in a rehabilitation-squat protocol, while [ALEX-GYM-1](phase8b7.md) defines depth through a hips-below-knees criterion. QEVD's clip-level “shallow” annotation does not establish equivalence to either. Their labels and scores were not pooled with this pilot.

**Decision:** The model misses the requested 0.75 precision target, is fragile to cropped feet, inherits source-label/view uncertainty, and lacks per-repetition labels. Keep the saved model as a research artifact only. Do not show named depth or back-posture feedback in the webcam yet. The existing frozen heel-lift detector and counting code were not changed by this pilot.

## Reproduction from this workspace

Run in the repository root using PowerShell. The original worker-ID JSON must already be available under `data/raw/qevd/`; the commands use official Qualcomm endpoints for the other metadata and clips. Data is ignored by Git.

```powershell
.\.venv\Scripts\python.exe -m dataset_audit.qevd_selective --initialize
.\.venv\Scripts\python.exe -m dataset_audit.qevd_selective --extract-labels
.\.venv\Scripts\python.exe -m dataset_audit.qevd_manifest
.\.venv\Scripts\python.exe -m dataset_audit.qevd_coach_metadata --initialize --extract
.\.venv\Scripts\python.exe -m dataset_audit.qevd_pilot --download --jobs 2
.\.venv\Scripts\python.exe -m dataset_audit.qevd_supplement --download
.\.venv\Scripts\python.exe -m dataset_audit.qevd_enrich_manifest
.\.venv\Scripts\python.exe -m dataset_audit.qevd_pose --estimator lite --mode train_depth --stride 2
.\.venv\Scripts\python.exe -m dataset_audit.qevd_pose --estimator lite --mode test_depth --stride 2
.\.venv\Scripts\python.exe -m dataset_audit.qevd_pose --estimator lite --mode depth_control --stride 2
.\.venv\Scripts\python.exe -m dataset_audit.qevd_pose --estimator lite --mode compare --stride 2
.\.venv\Scripts\python.exe -m dataset_audit.qevd_pose --estimator full --mode compare --stride 2
.\.venv\Scripts\python.exe -m dataset_audit.qevd_compare
.\.venv\Scripts\python.exe -m dataset_audit.qevd_feature_consistency
.\.venv\Scripts\python.exe -m dataset_audit.qevd_depth --estimator lite --stride 2
.\.venv\Scripts\python.exe -m dataset_audit.qevd_pose --estimator lite --mode compare --stride 1
.\.venv\Scripts\python.exe -m dataset_audit.qevd_rates
.\.venv\Scripts\python.exe -m dataset_audit.qevd_footfree
.\.venv\Scripts\python.exe -m dataset_audit.qevd_infer 00258930
```

Each creation step refuses to overwrite an existing report or artifact. If the initial pilot download report contains transient failures, run `qevd_pilot --download --retry --jobs 2` before pose extraction. On this already-populated workspace, use the existing files under `data/` for inspection instead of rerunning creation commands. `qevd_infer` prints a clip-level source-label probability, not a validated exercise instruction.

## Next step

Obtain source-specific, human-reviewed squat depth labels on side and front views, explicitly mark “observed,” “absent,” and “unassessable,” and reserve independent worker/recording groups before further model selection. Record rep boundaries for genuine per-repetition supervision. Train a feet-independent variant only after those labels and camera-view eligibility are available; this pilot's current feature set does not demonstrate cropped-feet reliability.

## Verification

`pytest tests -q -p no:cacheprovider --basetemp data/processed/qevd/pytest_tmp_final` passed **198 tests** after the eligibility correction. `pip check` reported no broken requirements and `git diff --check` passed. A sandboxed pytest run could not access its Windows temporary directory; the passing run used the same workspace outside that filesystem sandbox. The research inference CLI was also exercised on local clip `00258930`.
