# Phase 7: offline binary squat-form benchmark

This folder uses the **original REHAB24-6 correctness labels** for complete, source-annotated bodyweight squat repetitions. `incorrect=1` means the source `correctness` value is 0. It does **not** identify a named mistake, judge injury risk, or run in the webcam application. The previous counting experiments and curl tracker remain separate.

## Reproduce with the existing Python 3.12 environment

The nine Camera17 Phase 5 processed recordings and original `Segmentation.csv` must already be available. Commands run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m form.features
.\.venv\Scripts\python.exe -m form.eda
.\.venv\Scripts\python.exe -m form.experiment
.\.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider --basetemp=.test_tmp
.\.venv\Scripts\python.exe -m pip check
```

`form.features` verifies that each processed recording's repetition metadata matches the untouched source CSV and that source intervals are fully decoded. It reads **one Camera17 recording per participant**, so another camera view cannot duplicate a physical repetition. It writes ignored `data/processed/phase7/rep_features.csv` and `manifest.json`. `form.eda` writes ignored `reports/phase7/eda.json`, boxplots, distributions, and correlation plots. `form.experiment` writes nested participant-fold predictions, settings, metrics, feature-importance plots, and local fold models under ignored `reports/phase7/` and `data/models/phase7/`. No licensed source or participant-level output belongs in Git.

## Feature row and units

One row represents one **inclusive** source interval `[first_frame, last_frame]`, identified by `video_id:repetition_number`. The numerical input has **67 columns**:

| Group | Definition | Count |
| --- | --- | ---: |
| 2D knee angles, hip angles, torso inclination | Minimum, maximum, mean, population standard deviation, range within the rep; degrees | 25 |
| Hip x/y displacement | Same five statistics after subtracting the first **valid value within this rep**; torso lengths | 10 |
| Knee/hip/torso angular velocities | Mean, population standard deviation, maximum absolute value; degrees/second | 15 |
| Feature validity | Fraction of source frames with each of 12 usable raw features, from 0 to 1 | 12 |
| Left-right asymmetry | Mean and maximum absolute simultaneous knee-angle and hip-angle differences; degrees | 4 |
| Duration | `(last_frame - first_frame + 1) / 30`; seconds | 1 |

The 2D angles were computed in unmirrored, aspect-corrected image pixels in Phase 5; they depend on camera view. The original `hip_dx/hip_dy` are measured from the *start of the recording*. Rebasing them at each rep prevents the classifier from learning where the person stood relative to the first video frame. Validity uses Phase 5 visibility and image-bounds checks. If a feature is unavailable for the whole rep, its aggregate statistics stay `NaN`; the validity ratio is 0. Fold-local median imputation supplies numerical values to the classifiers without changing the saved raw row. Source participant, recording, repetition ID, boundaries, correctness, view, motion-capture flag, and full source annotation are preserved as **metadata** and excluded from `X`.

**Rep-level aggregation** summarizes a frame sequence into one fixed-length vector, allowing small tabular classifiers to learn from entire repetitions. It loses the exact time order, which remains available in the Phase 5 arrays. This benchmark therefore asks whether basic aggregate measurements carry any source correctness signal; it cannot explain which specific mistake occurred.

## Evaluation design and concepts

There are **nine outer leave-one-participant-out folds**. For each outer person, the other eight people participate in an **inner leave-one-participant-out selection** of just two candidate settings for Logistic Regression and two for Random Forest, ranked by mean inner balanced accuracy. The selected pipeline is fitted on all eight and predicts the ninth. Every recording and camera view of one person must stay in the same group; this experiment uses Camera17 only. **The former counting holdout people 2 and 5 are included in these folds because their previous results are already known.** No Phase 7 result is a genuinely fresh external test.

`DummyClassifier` always predicts the majority training class and tells us what a trivial baseline achieves. **Logistic Regression** learns a weighted linear combination of features and maps it through a sigmoid to an estimated incorrect-form probability; it is simple enough to inspect. **Random Forest** combines many decision trees and can represent nonlinear interactions but can overfit participant cues. Logistic uses training-fold median imputation, training-fold standardization, and `class_weight="balanced"`; the forest uses training-fold median imputation and balanced bootstrap class weights. The only inference threshold is the predefined 0.5. Models and imputers are refit inside each fold; no outer person's labels or feature statistics are used to fit or select that fold's model.

**Binary classification** distinguishes source correct versus incorrect. **Multiclass classification** would choose one mutually exclusive named mistake; **multilabel classification** would allow several simultaneous independently annotated mistakes. REHAB24-6 does not supply either named-error target. A confusion matrix uses rows for source truth and columns for prediction: `[[true correct, false alarm], [missed incorrect, true incorrect]]`. Accuracy can look high by predicting the common correct class, so report **balanced accuracy** (mean correct-class and incorrect-class recall), incorrect-class precision/recall/F1, macro F1, class support, average precision, and per-person errors. A participant bootstrap is descriptive only; nine people do not support a narrow generalization claim.

Correlated features may describe the same movement or a camera/view pattern; **correlation is not causation**. Exploratory permutation importance shuffles train-ranked features on each outer person and measures loss of balanced accuracy. It shows model reliance in this dataset, not that a feature causes incorrect form. Duration, missingness, hip movement, camera orientation, and participant-specific style can become **shortcuts** that predict source labels without representing general form quality. The experiment reports two predefined feature-removal checks; their differences are exploratory, because model settings were selected with the full feature set. Model probabilities are not calibrated. A future feedback system should validate confidence on new people and **abstain** when the view or required landmarks are unreliable, rather than turn a low-confidence binary result into a named correction.

## Specific-error dataset decision

The [Phase 7 source inventory](../dataset_audit/specific_errors.json) records confirmed and unresolved fields. [Fitness-AQA's author paper](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136980104.pdf) reports trainer-labelled back-squat errors such as knees inward, knees forward and shallow squat, but its source is weighted gym footage and [access requires a request](https://github.com/ParitoshParmar/Fitness-AQA). Exact downloadable label counts, participant IDs and model-redistribution rights are unresolved. [EC3D's author paper](https://openaccess.thecvf.com/content/ACCV2022/papers/Zhao_3D_Pose_Based_Feedback_For_Physical_Exercises_ACCV_2022_paper.pdf) lists 132 squat sequences from four people: 41 correct, 23 feet too wide, 23 knees inward, 21 not low enough and 24 front bent. Its [author repository](https://github.com/Jacoo-Zhao/3D-Pose-Based-Feedback-For-Physical-Exercises) links 25-joint 3D data, but an explicit dataset reuse license and compatibility with MediaPipe's estimated 33 landmarks remain unverified. [QEVD](https://www.qualcomm.com/developer/software/qevd-dataset) offers clip-level attributes and coach feedback under research terms, but relevant label counts, views and participant grouping have not been checked; its archives are very large. [Multi-View Fitness v3](https://data.mendeley.com/datasets/kgbb3yn47p/3) matches Spotter's bodyweight squat, alternating curl and standing dumbbell press variants across 26 people and three views, but only documents video-level good/bad labels, not named errors; three folder layouts duplicate the same footage.

**EC3D is the most concrete published named squat-error taxonomy with per-class counts**, conditional on license clarification and source-file inspection. Fitness-AQA is stronger for expert annotation but its weighted back squat is a different exercise variant and access is gated. Neither supports a Spotter specific-error classifier yet. A small alternative is consenting bodyweight-squat footage from roughly 12–20 independent people, one or two declared views, with two qualified trainers independently marking each rep's observable errors and `unknown` when a joint or view cannot support a decision. Adjudicate disagreements, keep each person's views together, and check per-error support before training. Do not derive these labels from the same joint-angle thresholds used as inputs.

## Observed EDA and binary baseline

The extractor retained **195 unique source reps from nine people**, with **134 correct and 61 incorrect** and **zero exclusions**. No aggregate feature column is entirely missing; **22 reps** have at least one raw feature invalid on some frames. Mean within-rep left-knee-angle validity is about **97.0%**. Class support is highly participant-dependent: person 2 has **1 incorrect among 22** while people 3, 5, 6 and 7 have approximately half incorrect. Front-view reps have 26 incorrect of 98; half-profile reps have 35 of 97. View, participant and label may therefore be entangled. The median 2D torso inclination differs (about **3.1° correct** versus **11.7° incorrect**), but this is an observational class difference, not a form standard. Several engineered features are near duplicates: left knee and left hip validity ratios correlate at 1.00, and knee-angle minimum and range correlate near −1.00. Regularization helps a linear model, but individual coefficient interpretations are unstable.

Nested participant-grouped outer-fold predictions give:

| Metric, incorrect is positive | Majority dummy | Logistic Regression | Random Forest |
| --- | ---: | ---: | ---: |
| Accuracy / balanced accuracy | .687 / .500 | **.749 / .759** | .692 / .638 |
| Incorrect precision / recall / F1 | 0 / 0 / 0 | **.571 / .787 / .662** | .508 / .492 / .500 |
| Macro F1 / average precision | .407 / .313 | **.731 / .674** | .639 / .462 |
| Confusion matrix `[[TN,FP],[FN,TP]]` | `[[134,0],[61,0]]` | `[[98,36],[13,48]]` | `[[105,29],[31,30]]` |

Logistic is the best **research baseline** under this protocol, but its participant-level incorrect F1 ranges from **0.10 to 1.00**. For person 2, it finds the single incorrect rep while falsely flagging **18 correct reps**. For person 7 it misses six of ten incorrect reps. A participant-resampled 95% descriptive F1 interval is approximately **0.45–0.86**, reflecting substantial uncertainty; this is not an external-test guarantee. `reports/phase7/` contains per-person results, confusion matrices, PR curves and predictions.

The exploratory train-ranked, outer-fold permutation checks show reliance on features such as within-rep hip displacement and torso movement. Removing duration and validity ratios changes Logistic F1 from **.662 to .630**; removing hip-offset features changes it to **.494**. The RF shows similar directional sensitivity. These ablations reuse full-feature-selected settings and are **not** independently tuned model comparisons. Hip travel may represent real motion or view/participant style; permutation importance cannot resolve that. No confidence threshold or abstention policy was fitted, and the model is not suitable for specific coaching feedback or deployment.

## Phase 8 decision gate

Before a named-error model, establish EC3D reuse and model-sharing terms, inspect its actual annotation files without executing untrusted pickle data, confirm whether each sequence has one exclusive instruction label, and map its calibrated 25-joint 3D skeleton to Spotter's 33 estimated MediaPipe landmarks by joint name and coordinate convention. Keep all cameras from one physical repetition and all data from one participant together. If its labels are mutually exclusive, test a small **multiclass** classifier for the four published squat mistakes plus correct; if independent simultaneous errors are actually annotated, use **multilabel** targets. Mark absent or unassessable error labels as **unknown**, not negative. With only four EC3D people, leave-one-person-out results would be exploratory and require independent external participants. If license or schema checks fail, use the consenting, trainer-reviewed bodyweight-squat protocol above. The REHAB24-6 binary model must never be renamed as a specific-error classifier.
