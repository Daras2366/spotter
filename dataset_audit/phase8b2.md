# Phase 8B.2: mistake-specific data and exploratory contrasts

Verified on 2026-12-08. [Machine-readable source and target registry](phase8b2_registry.json). This phase does **not** produce an independently validated mistake detector or a live coaching model. The source-specific contrasts below use staged REHAB26 instruction classes. All original source classes and original pose sequences remain local and unchanged.

## Rights and acquisition

| Source | Verified rights and access | Acquired here | Decision |
| --- | --- | --- | --- |
| [ALEX-GYM-1 repository](https://github.com/AhmedYasserrr/ALEX-GYM-1) and [paper](https://www.scitepress.org/Papers/2025/136694/136694.pdf) | The public repository links processed data and describes `squat.xlsx`, frontal/lateral pose JSON and frame folders. The paper says 295 squat videos within 670 total videos and 45 participants overall; it says six Boolean squat criteria. It does **not** establish squat-only participant count, the label unit or a dataset training license. The paper's CC BY-NC-ND license covers the paper, not necessarily the data. No code license was identified in the root listing. | None; linked Drive files were not downloaded. | **Blocked by data rights and metadata**. Do not infer permission from a public link. |
| [Zenodo Squat Dataset v1](https://zenodo.org/records/17558630) | Official record says **CC BY 4.0**, side-view square images, classes `Good`, `Bad Back` (spinal misalignment) and `Bad Heel` (improper foot positioning). `Dataset.zip` is **824,064,094 bytes**, published MD5 `cebeb32ac04dab34d4abe9686a9fc5d3`. Training with attribution is allowed by the listed license. The record does not specify subject IDs, original recording IDs, annotation protocol or whether heel lift specifically is present. | Official ZIP download authorized and locally stored under ignored `data/raw/zenodo_squat/`; local integrity and image inventory are recorded in ignored `reports/phase8b2/zenodo_archive.json`. | **Exploratory static-image source only** pending visual/semantic and subject-grouping review. `Bad Heel` is not silently mapped to heel lift. |
| [REHAB26-ViewAngles v1](https://zenodo.org/records/23018128) | CC BY-NC 4.0, academic/non-profit noncommercial research. The existing source annotation CSV and 30 pose arrays were previously checksummed. Five squat people, 554 physical repetitions, three synchronized cameras. | Existing local files only; no new REHAB26 download. | Eligible for **exploratory source-class contrasts**, not independent per-error negatives or production claims. |

### What the acquired Zenodo ZIP actually contains

The complete archive passed its official byte count and MD5, and all **3,814 ZIP members** passed CRC. Eight are directories; **3,806 are JPEG images**. There are no separate annotation, person-ID, video-ID or methodology files. Folder names are the source class labels, with capitalization differing between `train` and `test`:

| Original class folder | Train images | Test images | Total |
| --- | ---: | ---: | ---: |
| `Good` | 1,001 | 310 | 1,311 |
| `Bad back` / `Bad Back` | 984 | 338 | 1,322 |
| `Bad heel` / `Bad Heel` | 852 | 321 | 1,173 |

Images decode at **1072×1080** (2,725), **1080×1080** (376), **3456×3456** (132) or **720×720** (573). Thus 2,725 images are nearly square but **not exactly 1:1**, despite the record description. File names are class-local counters such as `Bad Back (100).jpg`; no original frame number, video, subject or session is supplied. The six locally inspected representative images appear to depict at least two settings/people and ordinary RGB photographs. That small visual check cannot establish the full dataset's origins, consent detail, number of people, or whether frames were augmented. Keep these images private locally.

There are **zero exact SHA-256 duplicate images**. A coarse 64-bit difference hash gave **671 same-hash groups involving 2,819 images**, including **8 groups spanning class folders**. A Hamming-distance-4 screen found **zero train/test pairs**, but that does **not** establish subject-independent splits; two frames of one person can have different hashes. Similar hashes across classes may be distinct nearby postures or label inconsistencies; a reviewer must inspect them before interpreting the classes. The provided `train`/`test` folders are therefore **not** accepted as a valid unseen-person benchmark. With unknown subject/recording grouping and broad class meanings, no static classifier was trained and no `Good` image was turned into an independently verified negative for heel lift or back alignment.

A separate **six-image technical pose sample** used the installed official MediaPipe Pose Landmarker Lite in CPU **IMAGE** mode, not VIDEO mode. Pose was detected in **6/6** images, with **20–27 of 33** in-frame landmarks above visibility 0.6. Normalized/world arrays and masks are in ignored `reports/phase8b2/zenodo_pose_sample.npz`; this is a modality check, not a training set or a pose-detection-rate estimate for all 3,806 images. No temporal ordering or complete repetitions were inferred from image numbers. The original 824 MB ZIP retains RGB data for later review.

### Draft message to ALEX authors (not sent)

> I am building a noncommercial research prototype for exercise-form analysis. May I download and train models on the ALEX-GYM-1 squat annotations and pose files? Please confirm the dataset license, permitted training and model-weight redistribution, whether consent covers those uses, the squat-only subject count and stable participant IDs, and whether the six Boolean criteria apply to each video, repetition or frame. I would cite your work and keep raw participant data private.

### Mistake-specific training inventory

Numbers distinguish source classes from independently reviewed observed/absent mistakes. `Unknown` counts are over the 202 nominal side observations for each REHAB26 task; the other 1,460 camera observations are unsupported views or source classes. The same five people supply both source-class sides of the contrast.

| Candidate target | Source | Original label | Eligible source-positive / comparator / unknown | Positive / comparator people | View; unit; input | Eligibility |
| --- | --- | --- | --- | --- | --- | --- |
| Depth | REHAB26 | `ERR_SHALLOW_SQUAT` vs `CORRECT` | 20 / 101 / 81 | 5 / 5 | nominal side; physical rep; 46 pose-stat columns | Exploratory contrast and grouped evaluation only |
| Heel lift | REHAB26 | `ERR_LIFTED_HEELS` vs `CORRECT` | 20 / 101 / 81 | 5 / 5 | nominal side; physical rep; 36 pose-stat columns | Exploratory contrast and grouped evaluation only |
| Inward knee **or ankle** | REHAB26 | `ERR_KNEES_INSIDE` | 56 source-positive physical reps; independently absent count unavailable | 5 source-positive; negative people unavailable | front candidate; rep; pose sequence | Future contrast only; source combines knee and ankle |
| Depth / flat feet / back | ALEX-GYM-1 | Six reported Boolean criteria | Squat label counts unavailable | Squat-only people unavailable | frontal/lateral reported; unit unverified; pose/RGB reported | Blocked by data rights and file metadata |
| Foot position / spinal alignment | Zenodo Squat Dataset | `Bad Heel` 1,173 / `Bad Back` 1,322 / `Good` 1,311 images | Exact named-error positives/absent counts unavailable; all 3,806 are unknown for narrow Spotter targets | Participant counts unavailable | side; image; RGB | Static exploratory source only; no credible unseen-person evaluation |

The candidate back label needs a representation that can observe the source-defined spinal criterion; torso tilt alone is insufficient. The prescribed 30-degree foot-angle and REHAB26 knees-forward labels are excluded from generic warnings. No cross-source target was merged, so no cross-dataset transfer result is claimed.

## REHAB26 contrast design

`squat_errors.independent` builds two **separate** binary tasks: `ERR_SHALLOW_SQUAT` versus source `CORRECT`, and `ERR_LIFTED_HEELS` versus source `CORRECT`. For each task, every other instructed error class is **unknown** and excluded. Source-correct controls are not independently reviewed negative labels for each mistake. A source rep appears at most once in each side-view task. All views and repetitions of one person stay in one leave-one-person-out fold. No hyperparameter search or threshold tuning uses the held-out person. Median imputation and scaling occur inside each training-fold pipeline. XGBoost positive weighting is calculated on training people only. The tested model family and settings are fixed in code.

The side view is selected by source nominal angle `abs(view_angle_deg) >= 75`; this is **not** a human view-quality judgment. Depth requires an observable knee angle and hip-above-knee relation around the lowest observed knee angle. Heel requires observable heel/toe geometry and knee angle (which includes ankle) near that bend, plus foot visibility over the interval and at its start. These deterministic checks assess input availability, not correctness. Any labels from other source classes remain excluded before view and pose checks. The reference uses 64-step masks, but the model input is target-specific **per-rep statistics**: 46 columns for depth and 36 for heel, including duration. Original variable-length sequences are preserved for later temporal work.

For each target, 121 of the 996 source-target-or-correct camera observations were eligible: 20 instructed error observations and 101 source-correct controls across all five people. The other 875 had unsupported views. The remaining 666 of 1,662 observations had an unrelated source class and were unknown for that target. All 121 side observations passed the deterministic mask check, so measured coverage is 121/996 = **12.1%** among contrast-labelled camera observations, or 121/202 = **59.9%** of nominal side observations overall after excluding unknown labels. These denominators mean different things; neither represents application coverage. Each eligible observation is a distinct physical rep in this source's changing orientation schedule. The narrow side-only subset has about four positives per person, so apparent performance is fragile.

Generated fold models, per-observation predictions and JSON metrics are under Git-ignored `data/models/phase8b2/` and `reports/phase8b2/`. The JSON includes original label SHA-256, feature order, support, per-person scores and model hashes; each saved pipeline is reloaded and checked against its own predictions. These local joblib files must only be loaded when trusted.

### Initial leave-one-person-out results

Each number below pools predictions made on the five held-out people, with fixed model settings and the two different source-specific label contrasts. `AP` is average precision. `CM` is TN/FP/FN/TP. Pooled AP ranks scores from different fitted folds and should be interpreted with care. The best-looking row was **not** selected as a deployed model.

| Target | Model | Precision | Recall | Positive F1 | Macro F1 | Balanced accuracy | AP | CM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Depth | Majority dummy | 0.000 | 0.000 | 0.000 | 0.455 | 0.500 | 0.164 | 101/0/20/0 |
| Depth | Logistic | 0.452 | 0.700 | 0.549 | 0.714 | 0.766 | 0.694 | 84/17/6/14 |
| Depth | Forest | 0.464 | 0.650 | 0.542 | 0.714 | 0.751 | 0.636 | 86/15/7/13 |
| Depth | RBF SVM | 0.480 | 0.600 | 0.533 | 0.713 | 0.736 | 0.667 | 88/13/8/12 |
| Depth | XGBoost | 0.593 | 0.800 | 0.681 | 0.802 | 0.846 | 0.753 | 90/11/4/16 |
| Heel | Majority dummy | 0.000 | 0.000 | 0.000 | 0.455 | 0.500 | 0.164 | 101/0/20/0 |
| Heel | Logistic | 0.633 | 0.950 | 0.760 | 0.849 | 0.921 | 0.975 | 90/11/1/19 |
| Heel | Forest | 0.818 | 0.900 | 0.857 | 0.914 | 0.930 | 0.958 | 97/4/2/18 |
| Heel | RBF SVM | 0.750 | 0.900 | 0.818 | 0.889 | 0.920 | 0.966 | 95/6/2/18 |
| Heel | XGBoost | 0.679 | 0.950 | 0.792 | 0.870 | 0.930 | 0.935 | 92/9/1/19 |

Depth XGBoost positive F1 ranged **0.533–0.857** across people; heel XGBoost ranged **0.667–1.000**. Thus pooled scores obscure meaningful participant variation. They also cannot be compared directly with Phase 8B.1 six-class macro F1, because the labels, views and sample supports differ. These are exploratory source-class discrimination results, not independently validated mistake detection. The prediction CSVs support local review of high-confidence errors: the final depth XGBoost made **8** incorrect predictions with score at least 0.8, and the heel XGBoost made **4**. No trainer has yet reviewed those predictions. SVM decision scores are not calibrated probabilities, so no 0.8 confidence count is reported for SVM.

On the selected matrix, **16.46%** of depth cells and **5.33%** of heel cells are missing and imputed inside each training fold. The quality gate does not make every feature available, and imputation does not create a verified observation.

## Reproduce

From the repository root with licensed Phase 8A.3 local data:

```powershell
New-Item -ItemType Directory -Force data/raw/zenodo_squat | Out-Null
curl.exe -L --fail --retry 3 --continue-at - --output data/raw/zenodo_squat/Dataset.zip https://zenodo.org/records/17558630/files/Dataset.zip?download=1
.\.venv\Scripts\python.exe -m squat_errors.independent insufficient_depth
.\.venv\Scripts\python.exe -m squat_errors.independent heel_lift
.\.venv\Scripts\python.exe -m dataset_audit.zenodo_squat
.\.venv\Scripts\python.exe -m dataset_audit.zenodo_pose_sample
.\.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider --basetemp=.test_tmp
.\.venv\Scripts\python.exe -m pip check
git diff --check
```

The Zenodo audit command requires the already authorized ZIP at `data/raw/zenodo_squat/Dataset.zip`; it verifies official byte count, MD5 and every ZIP member CRC before inspecting images. It writes local sample images only to ignored `reports/phase8b2/`; do not commit or publish them.

## Interpretation and next evidence gate

The contrast models answer “does this staged, source-labelled repetition resemble the instructed error class more than source-correct controls?” They do **not** answer whether an arbitrary squat contains a named error, whether several errors coexist, or whether an error is absent in an unreviewed repetition. There are only five staged REHAB26 people, the prepared data was already inspected in earlier phases, and the side-view subset is small. A future credible model needs independently reviewed observed/absent/unknown labels, more unseen people, and direct view/occlusion assessment. Do not merge ALEX, Zenodo or REHAB26 targets until original label meanings, annotation units, pose/RGB compatibility and rights are independently verified.

**Next priorities:** continue depth and heel as **exploratory only**; both now have a measurable grouped source-class baseline, but both need trainer-reviewed per-error absences and more independent people. Keep inward knee-or-ankle movement as a third **data-limited future target**, preserving the source's combined definition and using frontal views. Back alignment is **blocked by label semantics and modality validation**. ALEX remains **blocked by permissions**. The smallest next task is a trainer-reviewed, consented, multi-person squat annotation pilot with `observed`/`absent`/`unknown` for depth and heel, plus a documented side-view assessability judgment. Fresh participants must be reserved for evaluation. No model here is ready for application integration.
