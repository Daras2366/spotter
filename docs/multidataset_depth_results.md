# Squat depth multi-dataset experiment

Executed locally from existing pose and feature caches on 2026-12-12. Reproduce with
`.\.venv\Scripts\python.exe -m squat_errors.multidataset_depth`. Complete metrics,
including every confusion matrix, are in `reports/multidataset_depth_v1/report.json`.
The QEVD common-feature matrix is cached alongside it. No production model changed.

## Target and data audit

The sources measure related but non-equivalent targets:

| Source | Positive | Negative | Unit and grouping | Eligible observations |
| --- | --- | --- | --- | ---: |
| ALEX-GYM-1 | Lateral indexed sample fails `Hips are lower than knees level (1 point) L` | Criterion met | 16 sampled poses; 59 recording pairs; participant identities unavailable | 293/295, 243 positive / 50 negative |
| REHAB26 | Instructed `ERR_SHALLOW_SQUAT` | Instructed `CORRECT` | Completed physical rep; five participant groups | 121, 20 positive / 101 negative |
| QEVD | Whole clip tagged `squats - shallow` without contradictory depth tags | Selected 90-degree controls without shallow tag | Whole clip; worker IDs, not verified performer IDs | Train 480/482, 165 positive / 315 negative; fixed holdout 71/75, 36 positive / 35 negative |

REHAB26 excludes 666 observations with another instructed class and 875 with unsupported nominal view. The QEVD quality gate excludes two training and four holdout clips; 11 of the original 12 holdout worker groups remain. QEVD view is not annotated as a reliable side view; the prior manual audit found mostly front or oblique footage. The source units and criteria prevent a shared clinical or coaching label. The [QEVD research license](https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/Dataset-Research-License-Feb-25-2025.pdf) restricts combining its data with third-party data, so QEVD was never included in a pooled fit. ALEX+REHAB26 pooling below is an exploratory proxy only.

## Common representation and protocol

The script reuses cached ALEX lateral summaries, REHAB26 fixed pose-feature sequences, and QEVD Tasks Lite landmarks. It creates the same 30 columns for all three sources: minimum, maximum, mean, range, and observed fraction of left/right knee angle, hip angle, and torso-scaled hip-above-knee height. QEVD's normalized horizontal coordinate is aspect-corrected before deriving geometry. Missing landmarks remain missing; imputation is fitted within each training fold. A sample needs at least 25% valid hip/knee height observations on one side.

Each classifier uses the same fixed features and a 0.5/default decision threshold. Models are Logistic Regression, radial SVM, Random Forest, and XGBoost. Training weights equalize classes within each source and equalize source contributions in the ALEX+REHAB26 proxy. ALEX uses five recording-grouped folds; REHAB26 leaves one participant out; QEVD uses five worker-grouped development folds and the previously fixed unseen-worker holdout. No source group crosses its train/test boundary. The original ALEX logistic architecture was refit on **the identical ALEX folds** for a fair baseline; its frozen all-ALEX artifact was evaluated only on other sources.

Confusion matrices below use `[TN, FP, FN, TP]` with shallow or failed depth criterion as positive.

## Single-source grouped out-of-fold results

| Source | Classifier | Precision | Recall | F1 | `[TN, FP, FN, TP]` |
| --- | --- | ---: | ---: | ---: | --- |
| ALEX | Existing logistic refit | .920 | .757 | .831 | [34, 16, 59, 184] |
| ALEX | SVM | .921 | .811 | .862 | [33, 17, 46, 197] |
| ALEX | Random Forest | .898 | .868 | .883 | [26, 24, 32, 211] |
| ALEX | XGBoost | .886 | .864 | .875 | [23, 27, 33, 210] |
| REHAB26 | Logistic | .500 | .800 | .615 | [85, 16, 4, 16] |
| REHAB26 | SVM | .591 | .650 | .619 | [92, 9, 7, 13] |
| REHAB26 | Random Forest | .536 | .750 | .625 | [88, 13, 5, 15] |
| REHAB26 | XGBoost | .667 | .800 | .727 | [93, 8, 4, 16] |
| QEVD development | Logistic | .498 | .673 | .572 | [203, 112, 54, 111] |
| QEVD development | SVM | .485 | .673 | .563 | [197, 118, 54, 111] |
| QEVD development | Random Forest | .534 | .667 | .593 | [219, 96, 55, 110] |
| QEVD development | XGBoost | .517 | .655 | .578 | [214, 101, 57, 108] |

ALEX's 243/293 positive prevalence makes positive-class F1 alone misleading: an all-positive classifier would score about .907 F1 while failing every negative. The report JSON includes macro F1 for all models.

## QEVD fixed holdout and prior-model comparison

All rows below use the **same 71 quality-eligible clips** from the fixed holdout.

| Model | Precision | Recall | F1 | `[TN, FP, FN, TP]` |
| --- | ---: | ---: | ---: | --- |
| New common-feature Logistic | .649 | .667 | .658 | [22, 13, 12, 24] |
| New common-feature SVM | .659 | .750 | .701 | [21, 14, 9, 27] |
| New common-feature Random Forest | .684 | .722 | .703 | [23, 12, 10, 26] |
| New common-feature XGBoost | .686 | .667 | .676 | [24, 11, 12, 24] |
| Prior QEVD-only research model | .683 | .778 | .727 | [22, 13, 8, 28] |

These clip-level source-tag scores cannot validate feedback on completed webcam reps. The prior QEVD model remains a research artifact, not the production ALEX depth model.

## Exploratory ALEX+REHAB26 pooled fits

The ALEX and REHAB26 labels were temporarily treated as a proxy binary target to test whether a shared geometry representation helps. Both source groups were held out together in each of five folds.

| Classifier | ALEX precision / recall / F1 | ALEX matrix | REHAB26 precision / recall / F1 | REHAB26 matrix |
| --- | --- | --- | --- | --- |
| Logistic | .911 / .802 / .853 | [31, 19, 48, 195] | .531 / .850 / .654 | [86, 15, 3, 17] |
| SVM | .939 / .761 / .841 | [38, 12, 58, 185] | .586 / .850 / .694 | [89, 12, 3, 17] |
| Random Forest | .896 / .745 / .813 | [29, 21, 62, 181] | .607 / .850 / .708 | [90, 11, 3, 17] |
| XGBoost | .900 / .778 / .834 | [29, 21, 54, 189] | .552 / .800 / .653 | [88, 13, 4, 16] |

No pooled model exceeds the best source-specific grouped F1 on both sources. The pooled SVM scored .722 F1 on the QEVD holdout, but falsely marked 26 of 35 reference clips as shallow; that result does not establish transfer.

## Cross-source generalization

| Trained on / evaluated on | Precision | Recall | F1 | `[TN, FP, FN, TP]` |
| --- | ---: | ---: | ---: | --- |
| Frozen production ALEX Logistic → REHAB26 | .296 | .800 | .432 | [63, 38, 4, 16] |
| Frozen production ALEX Logistic → QEVD holdout | .518 | .806 | .630 | [8, 27, 7, 29] |
| REHAB26 XGBoost → ALEX | .862 | .514 | .644 | [30, 20, 118, 125] |
| REHAB26 XGBoost → QEVD holdout | .522 | .972 | .680 | [3, 32, 1, 35] |
| QEVD Random Forest → ALEX | .933 | .230 | .370 | [46, 4, 187, 56] |
| QEVD Random Forest → REHAB26 | .269 | .900 | .414 | [52, 49, 2, 18] |

The JSON report contains all 12 single-source cross-evaluations and four pooled-to-QEVD comparisons. These tests compare source annotations, not a harmonized ground truth. Several high-recall transfers merely predict shallow for most controls.

## Decision

No candidate model was saved or promoted. The common-feature QEVD models underperform the prior QEVD research model on an identical holdout, the ALEX+REHAB26 proxy does not dominate its single-source counterparts, and cross-source false-warning rates are high. Source labels, views, and observation units remain incompatible with a validated common depth target. The production ALEX artifacts and model-loading path remain unchanged.

Focused verification: 15 tests passed with `.\.venv\Scripts\python.exe -m pytest tests/test_multidataset_depth.py tests/test_alex_gym.py tests/test_qevd_common_features.py tests/test_qevd_depth.py tests/test_independent_errors.py -q -p no:cacheprovider --basetemp reports/multidataset_depth_v1/pytest_run`.
