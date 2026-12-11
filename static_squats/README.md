# Phase 8B.3: exploratory static squat source-image models

This package studies the [Zenodo Squat Dataset v1](https://zenodo.org/records/17558630) **as its original three image-folder classes**: `Good`, `Bad Back`, `Bad Heel`. The archive is CC BY 4.0. None of those folders is an independently reviewed Spotter error label; `Good` is not universal absence of errors, `Bad Heel` is not automatically heel lift, and `Bad Back` is not verified lumbar rounding. The local pretrained ResNet18 weights come from the [official TorchVision model](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) and have SHA-256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`. TorchVision code has a [BSD 3-Clause license](https://github.com/pytorch/vision/blob/main/LICENSE); do not assume that settles redistribution rights for derived weights or participant imagery. All datasets, caches, reports, predictions and model artifacts stay Git-ignored.

## Frozen data protocol

The verified 824,064,094-byte archive contains **3,806 readable JPEGs**: 1,311 `Good`, 1,322 `Bad Back`, 1,173 `Bad Heel`. Dimensions are 1072×1080 (2,725), 1080×1080 (376), 3456×3456 (132) or 720×720 (573). No separate subject IDs, recording IDs, timestamps or annotation method file exists in the ZIP. Filenames are class-local counters. A private contact sheet at `reports/phase8b3/zenodo_contact.jpg` samples each folder across its sorted image list; the representative photos show multiple people and settings, and some classes appear visually interpretable, but a trainer has not adjudicated the labels.

`static_squats.manifest` hashes each image and builds **label-blind, connected components** from 64-bit image difference hashes at Hamming distance ≤4. It freezes `manifest.csv` and `split.json` **before model training**. There are **29 similarity groups** (size 1–631), including **8 with more than one source class**. The existing source `test` partition is kept as an exploratory test: 969 images in 5 groups. Within the source `train` partition, a group-aware development split yields **1,922 train images / 915 validation images**, in **21 / 3 groups**. The validation split was chosen from group folds using development class balance only. No exact image bytes duplicate; the prior hash audit found no train/test pair within distance 4. Similarity groups do **not** establish distinct people or true recordings. One person may occur in several groups, and one group may contain several people. Thus none of the results below is an unseen-participant estimate.

The IMAGE-mode MediaPipe Lite extractor processed all **3,806** images on CPU in **145.55 s**. It detected a pose in **3,785 (99.45%)**. Detection by original folder was Good 1,311/1,311, Bad Back 1,301/1,322 and Bad Heel 1,173/1,173. At visibility ≥0.6 with in-frame x/y, mean 33-joint validity was **71.37%**; bilateral knee 51.23%, ankle 53.85%, heel 60.29%, toe 61.78%, hip and shoulder 99.45%. Out-of-frame x/y affected 0.136% of all landmark slots. Normalized and available world coordinates, visibility, masks, IDs, original image dimensions and source labels are stored in 64-image, resumable `pose_chunks` under ignored `data/processed/zenodo_static/`. An existing checkpoint must match image IDs, manifest hash, model hash and array schema before it is reused. No VIDEO tracking state crosses independent images.

The static feature matrix is **(3806, 118)**: 19 joint/foot/torso measurements, 66 hip-relative 2D joint coordinates and 33 landmark visibility values. Its finite-value mask is saved separately; **24.16%** of matrix cells are missing, not zero-filled. Normalized x is multiplied by image width/height before 2D angles and distances, so x and y use equal pixel-height units. Hip-relative coordinates are divided by torso length. These measurements cannot directly describe lumbar spinal curvature. A predefined input-quality gate requires a detected pose, a visible shoulder/hip and one complete hip–knee–ankle–heel–toe side. It accepts **3,597/3,806 images** and rejects 188 for missing lower-body/foot inputs and 21 for no pose. On the frozen partitions, eligible train/validation/test counts are **1,838 / 859 / 900**; test coverage is **900/969 = 92.9%**. The gate tests observability; it never creates a class label.

## Measured model results

All rows use the same **900 quality-eligible source-test images**, with original folder labels and no participant claims. The 3-class models use predefined settings; imputation, scaling and class weighting are fit only on development images. The supplied source-test partition was not used to choose epochs or tune settings. The following are **source-split scores**, not held-out-person performance.

| Three-class model | Macro F1 | Balanced accuracy | Accuracy | Training time |
| --- | ---: | ---: | ---: | ---: |
| Most-frequent dummy | 0.169 | 0.333 | 0.340 | 0.11 s |
| Stratified dummy | 0.347 | 0.348 | 0.348 | 0.09 s |
| Pose Logistic Regression | 0.803 | 0.811 | 0.808 | 0.17 s |
| Pose Random Forest | 0.878 | 0.877 | 0.877 | 2.20 s |
| Pose RBF SVM | 0.771 | 0.770 | 0.772 | 0.42 s |
| Pose XGBoost | **0.918** | **0.917** | **0.917** | 4.00 s |
| Frozen ResNet18 + linear head, full image | 0.545 | 0.591 | 0.571 | 0.91 s rerun head fit; 44.30 s initial embedding pass |
| Frozen ResNet18 + linear head, person crop | 0.485 | 0.493 | 0.491 | 1.00 s rerun head fit; 48.11 s initial embedding pass |
| ResNet18 layer4 + head fine-tuned, full image | 0.485 | 0.607 | 0.586 | 147.11 s CPU rerun |

The source-test class F1 values for pose XGBoost are **Good 0.872, Bad Back 0.976, Bad Heel 0.908**. The frozen full-image RGB model reaches **0.563 / 0.749 / 0.322**; its person-crop version reaches **0.522 / 0.504 / 0.429**. Fine-tuning reaches **0.657 / 0.774 / 0.024** and recognizes only **4 of 320** eligible Bad Heel images. It trained on 1,838 images in batches of 32 with ImageNet normalization, full-image resize to 160×160 (no center crop that could remove feet), pretrained layers 1–3 frozen, layer4/head trainable, three maximum epochs and patience 2. Training-only class weights were used. Validation macro F1 was **0.323 / 0.299 / 0.323** over epochs 1–3; epoch 3 was selected by the predefined strict validation-F1 rule. The train loss fell to 0.002 while validation cross-entropy rose to 2.632, a severe train/validation gap. The CPU run used 16.9 GB RAM and PyTorch 2.15.0+cpu; no CUDA device was available. TorchVision was updated from 0.29.0 to compatible 0.29.2+cpu after the first run.

The two additional **source-category contrasts** exclude the unrelated third folder and use the same image IDs and quality policy:

| Source contrast | Best fixed pose model by test macro F1 | Macro F1 | Average precision | Test confusion TN/FP/FN/TP |
| --- | --- | ---: | ---: | --- |
| `Bad Heel` vs `Good` | XGBoost | 0.892 | 0.961 | 253/53/14/306 |
| `Bad Back` vs `Good` | XGBoost | 0.990 | 0.996 | 306/0/6/268 |

These binary rows are **not** independent heel-lift or lumbar-error detection. Full six-model tables, precision/recall, FPR, group scores, validation scores, timings and predictions are in ignored `reports/phase8b3/pose_*.json` and CSVs. The binary heel contrast still flags **53 of 306** Good test images as Bad Heel (17.3% false-positive rate).

## Shortcut and confidence checks

- A validity/visibility-only Logistic Regression reaches **0.476** macro F1 on the same source test, above dummy. Missing landmarks carry source-class information. A fixed-border-color background descriptor reaches **0.176** macro F1; its central mask may leave anatomy at borders and removes much scene detail, so the weak score does not rule out visual shortcuts.
- The pose XGBoost's largest importances include **face/head coordinates** (`joint_9_y_torso`, `joint_6_y_torso`) as well as heel/foot measurements. A post-hoc no-face ablation scores **0.864**, and geometry-only scores **0.796**. Those ablations were performed after inspecting test results; they diagnose dependence on representation, **not** a fresh model-selection comparison. Feature importance is not causal explanation.
- Pose XGBoost makes **55 wrong predictions at confidence ≥0.8**. Of the 900 eligible test images, 829 meet that illustrative threshold (92.1% assessed coverage); assessed macro F1 is 0.932. No threshold was calibrated or approved, and rejecting lower-confidence images cannot justify deployment. Reliability bins and full coverage are in the ignored JSON. The frozen RGB model makes **262** high-confidence errors. Fine-tuned RGB is often uncertain and fails Bad Heel, so its low high-confidence-error count is not an improvement.
- A private three-image horizontal-band occlusion sheet and probabilities are in `reports/phase8b3/rgb_occlusion.*`. Masking creates out-of-distribution inputs; changes in scores do not prove that a model understands the back or foot.
- Difference-hash groups do not cross the frozen source split at distance ≤4, yet source identities and video continuity remain unknown. Several same-hash groups cross folder labels. Two visually inspected cross-class images appear to show nearby postures of the same person and scene; their differing labels may reflect the instant pictured, not necessarily an annotation error. No reviewer adjudication exists.

## Transfer to REHAB26

Both sources have 33 MediaPipe-style joints, so knee/hip/foot/torso **geometry code** can be applied after checking aspect ratio, landmark convention and estimator/version differences. They do **not** share a verified prediction target: Zenodo is a static image folder category; REHAB26 labels a whole repetition by staged instruction. A rep-level lifted-heels label does not say that every frame has a lifted heel. `Bad Back` has no verified matching REHAB26 class. REHAB26 has only **one locally acquired verified RGB recording** for this purpose, from one participant. Therefore **no supervised cross-source evaluation or label merging was run**, and no claim that Zenodo improved REHAB26 is made. More RGB files alone would not resolve the label mismatch.

## Reproduce from the repository root

The ZIP must be obtained from the [official Zenodo record](https://zenodo.org/records/17558630) and placed at `data/raw/zenodo_squat/Dataset.zip`; the archive's expected MD5 is `cebeb32ac04dab34d4abe9686a9fc5d3`. The official ResNet18 weights can be obtained with the commands below. The MediaPipe Lite task model is fetched by the existing `scripts.setup.download_model` module. `manifest` must run before model training; changing its frozen split requires an explicitly new dataset version. These commands never edit the live webcam path:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.setup.download_model
New-Item -ItemType Directory -Force data/models/phase8b3 | Out-Null
Invoke-WebRequest https://download.pytorch.org/models/resnet18-f37072fd.pth -OutFile data/models/phase8b3/resnet18-f37072fd.pth
Get-FileHash data/models/phase8b3/resnet18-f37072fd.pth -Algorithm SHA256
.\.venv\Scripts\python.exe -m dataset_audit.zenodo_squat
.\.venv\Scripts\python.exe -m static_squats.manifest
.\.venv\Scripts\python.exe -m static_squats.extract
.\.venv\Scripts\python.exe -m static_squats.features
.\.venv\Scripts\python.exe -m static_squats.classical three_class
.\.venv\Scripts\python.exe -m static_squats.classical bad_heel_vs_good
.\.venv\Scripts\python.exe -m static_squats.classical bad_back_vs_good
.\.venv\Scripts\python.exe -m static_squats.rgb cache
.\.venv\Scripts\python.exe -m static_squats.rgb frozen --mode full
.\.venv\Scripts\python.exe -m static_squats.rgb frozen --mode crop
.\.venv\Scripts\python.exe -m static_squats.finetune --epochs 3
.\.venv\Scripts\python.exe -m static_squats.shortcuts
.\.venv\Scripts\python.exe -m static_squats.interpret
.\.venv\Scripts\python.exe -m static_squats.ablations
.\.venv\Scripts\python.exe -m static_squats.occlusion
.\.venv\Scripts\python.exe -m static_squats.report
.\.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider
.\.venv\Scripts\python.exe -m pip check
git diff --check
```

`manifest.csv`, `split.json`, pose chunks, features, RGB caches and frozen embeddings live under ignored `data/processed/zenodo_static/`. If an RGB cache was interrupted before its identity sidecar was written, run `python -m static_squats.rgb cache --rebuild` to regenerate it. Model joblib/state-dict files and the official pretrained weights live under ignored `data/models/phase8b3/`. Private per-image predictions and plots live under ignored `reports/phase8b3/`. Models are reloaded and checked against their saved source-test predictions, and artifacts record source/weight hashes and feature or image preprocessing. Loading joblib is safe only for locally trusted artifacts. No model is integrated into Spotter's live curl prototype.

## What this means for the project

The strongest static pose score is worth studying, **not** a validated workout-coach result. It may separate the source's staged visual categories partly through posture, visibility, face/head position or recording conditions. RGB transfer did not outperform pose here, and fine-tuning overfit the available development groups. The next valuable work is **more independently labelled participants and explicit per-error review**, especially for depth and heel. An external cohort with people unseen in any source is needed before claims about generalization. New deep temporal models or additional CNN architectures are not justified by this experiment alone.

| Spotter target | Phase 8B.3 readiness |
| --- | --- |
| Insufficient depth | Requires independently reviewed rep-level depth labels and more people; Zenodo has no depth class. |
| Heel lift | Promising *source-category* separation, but `Bad Heel` semantics and independent per-error labels are unverified. |
| Inward knee or ankle movement | Unsupported by Zenodo's three categories; needs front-view labels and suitable views. |
| Back alignment | `Bad Back` is a broad source folder; MediaPipe joints cannot directly observe lumbar curvature. Requires reviewed labels and potentially RGB evidence. |
| Lateral torso movement | Unsupported by these static source categories; requires relevant views and temporal labels. |

For interviews: a **frozen feature extractor** uses pretrained weights to turn RGB into 512 numbers without updating the backbone, then trains a small head. **Fine-tuning** updates some pretrained layers on the new labels. **Macro F1** gives each class equal weight; **balanced accuracy** averages class recalls, which helps expose poor `Bad Heel` detection. A **group-aware split** keeps near-similar images together, but only verified subject IDs can support an unseen-person claim. **Shortcut learning** means predicting from correlated cues such as backgrounds or missing landmarks rather than the intended movement. All scores here concern source folders, and a model score cannot replace independent annotation of a specific mistake.
