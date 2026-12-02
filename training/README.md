# Phase 6: preliminary supervised squat repetition detection

This experiment uses REHAB24-6 Camera17 only. It keeps the webcam and curl tracker unchanged. The [source record](https://zenodo.org/records/13305826) is CC BY-NC 4.0 and additionally describes academic/nonprofit noncommercial research use; check rights before product use or redistribution. Raw videos, processed arrays, reports and the fitted model stay under Git-ignored `data/` and `reports/`.

## Run from PowerShell

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m dataset_audit.download_metadata
.\.venv\Scripts\python.exe download_model.py
.\.venv\Scripts\python.exe -m offline.acquire_squats
.\.venv\Scripts\python.exe -m offline.acquire_squats --download
.\.venv\Scripts\python.exe -m offline.process_all_squats
.\.venv\Scripts\python.exe -m training.experiment
.\.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider --basetemp=.test_tmp
```

The acquisition command first prints the exact Camera17 file sizes and already-present files. `--download` fetches only missing individual ZIP members via HTTP byte ranges and checks each ZIP CRC. `process_all_squats` reuses an existing extraction only when its version, source/model hashes and alignment match. It writes `reports/phase6/camera17_audit.json`. `training.experiment` writes the split, chosen configuration, test scores, two test plots and `data/models/phase6/squat_rf.joblib`. The model artifact is for local research, not deployment.

## What X and y mean

Each video's Phase 5 raw feature matrix is `(frames,12)`. At frame `t`, a **causal sliding window** contains only frames up to `t`; it never sees future frames. For each of 12 raw measurements, the training code computes current value, mean, standard deviation, minimum, maximum, first-to-last change, valid fraction and current validity. Thus `X` has **96 columns** per frame. Windows reset at video boundaries. Missing values remain explicit in the raw arrays and are represented in `X` through validity columns. A median imputer fills missing numerical statistics after being **fit on training participants only** within each fold. It never treats unknown source labels as negative.

`y=1` on the source `last_frame` and two preceding frames of each annotated repetition; `y=0` on earlier frames **inside that repetition interval**. Three terminal frames are a declared training target width, not three independent repetitions. Frames outside source-annotated intervals are excluded from supervised training, because their activity is unknown. The binary correctness label is preserved in Phase 5 outputs but not used here. The same physical repetition seen by two cameras is one event; Camera18 is excluded from this initial training comparison.

## Trees, imbalance and grouped validation

A decision tree asks feature questions such as whether recent knee-angle change is below a value. At each split it seeks lower **Gini impurity**, `1 - sum(class_probability²)`. A Random Forest averages many trees built from randomized training samples and feature choices, reducing the instability of one tree. Completion frames are sparse relative to other annotated frames, so the forest uses `class_weight="balanced_subsample"`, which gives the rare event class more influence. This does not manufacture extra labels.

The deterministic seed-42 split reserves participants **2 and 5** as untouched test subjects; the other seven are development subjects. Phase 5 pilot participants 4 and 9 were already inspected, so they were excluded from the test draw. Every view of a person stays in one group, and only Camera17 is used. **Leave-one-participant-out** validation on the seven development subjects selects the window/model candidate and event decoder. Every validation fold fits its imputer and forest on the other six development people. The final imputer and forest are fitted on all seven development participants, then scored once on the two held-out participants. This grouped cross-validation avoids leakage from putting the same person's frames or views in both training and validation. The small number of people still makes the result uncertain; this is an initial benchmark, not a reliable deployment claim.

The squat-specific **rule benchmark** uses a causal knee-angle drop followed by a rise. It has separate movement-detection settings tuned on the development participants and makes no form-correctness judgment. It does not reuse or change the curl tracker.

## Decoding and metrics

The Random Forest predicts a probability per frame. A causal **event decoder** emits one completion when probability first crosses a development-selected threshold and applies a development-selected minimum separation. This prevents one long high-probability run from producing many counts. A source endpoint and predicted event match if they are within **15 frames (0.5 s at 30 FPS)**. Matching is one-to-one: a duplicate prediction cannot claim the same source rep twice. Precision is `TP/(TP+FP)`, recall is `TP/(TP+FN)`, and F1 is their harmonic mean. Count MAE is the mean absolute difference between scored predicted events and source rep counts per video. Exact-count accuracy is the fraction of videos with equal counts. Matched event latency is prediction frame minus source `last_frame`; negative means early.

Only events inside an annotated interval or up to 15 frames after its endpoint are **scored**. Predictions elsewhere are reported as unscored because the footage lacks verified activity labels. Therefore the reported count MAE and exact-count accuracy are **annotation-region conditional**, not whole-video counting claims. False events per idle minute are unavailable until idle footage is independently verified. The test plots show knee angles, source repetition boundaries, forest probabilities and both models' decoded events; shaded intervals are the known source regions.

## Limits and next review

The annotation convention is inferred as inclusive from adjacent source intervals; one-frame timing uncertainty remains. Camera17 includes front and half-profile views and 2D angles are view-dependent. The dataset has only nine squat participants, one Camera17 recording each. Report per-person scores and avoid generalization claims from two held-out people. Review the model against the rule benchmark and inspect errors before considering a GRU or TCN. No form-error classifier or deep sequence model is built here.

## Observed run (2026-12-02)

The seven newly acquired Camera17 files totaled **186,561,778 compressed bytes**, checked against ZIP CRCs. All nine Camera17 recordings yielded **30,028 decoded frames, 195 unique source repetitions, 100% pose detection and zero missing annotated frames**. Detection does not prove landmark accuracy. Across frames, left knee-angle validity was **97.10%**, right knee-angle validity **99.85%**, and torso-inclination validity **100%**. Per-video rates for all 12 features are in `reports/phase6/camera17_audit.json`. The extra Camera18 view of PM_038 was retained for QC but excluded from training and counting totals.

The seven development subjects supplied **15,681 known annotated frames**: 459 positive terminal frames and 15,222 earlier negative frames. Another 8,126 unannotated development frames were excluded from supervision. The two test subjects supplied 3,692 known frames (126 positive, 3,566 negative), with 2,529 unannotated frames excluded. These are frame labels, not unique-repetition counts. The selected forest used a 45-frame window (1.5 s), depth 8, minimum leaf size 10, 60 trees, `balanced_subsample`, probability threshold 0.45 and 30-frame event separation. The development-selected rule used a 20-degree movement drop, 90% recovery, EMA alpha 0.3 and 15-frame separation. These rule parameters detect movement cycles; they are **not** exercise correctness thresholds.

| Held-out, annotation-region conditional | Random Forest | Squat rule |
| --- | ---: | ---: |
| Event TP / FP / FN | 30 / 17 / 12 | 30 / 12 / 12 |
| Precision / recall / F1 | 0.638 / 0.714 / **0.674** | 0.714 / 0.714 / **0.714** |
| Count MAE / exact-count accuracy | 2.5 / 0 of 2 videos | 0.0 / 2 of 2 videos |
| Mean matched-event timing | 279 ms early | 290 ms early |
| Events outside scored regions | 1, unscored | 2, unscored |

The development leave-one-person-out F1 was **0.706** for the forest and **0.569** for the rule. On held-out participant 2 (`PM_022`, 22 source reps), forest F1 was 0.870 and rule F1 1.000. On participant 5 (`PM_043`, 20 source reps), forest F1 was 0.465 and rule F1 0.400. The rule predicted exactly 20 scored events for participant 5 but matched only eight; its perfect count there hides 12 missed and 12 extra events. Review the two `*_test_plot.png` files before changing any settings. These two held-out people do not support a credible population performance claim, and no full-video or idle false-event metric is available without verified negative footage.
