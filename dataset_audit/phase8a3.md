# Phase 8A.3: REHAB26 squat preparation and exploratory EDA

This is a **real-data preparation milestone**, dated 2026-12-06. It uses the [official REHAB26-ViewAngles v1 record](https://zenodo.org/records/23018128) and its original `Segmentation.csv`; no classifier was trained. The source permits academic/non-profit, **noncommercial research** under CC BY-NC 4.0 and asks for a paper citation. The raw files, participant-level index, RGB frame overlays and plots are local and Git-ignored. Do not redistribute them as Spotter assets.

## Acquisition and source integrity

`rehab26_acquire.py` enumerates annotated squat video IDs, requires exactly three cameras and 2D/3D arrays for each, then extracts the **30 corresponding members** from the official pose ZIP using HTTP ranges. Each member was checked against its ZIP size/CRC, and a SHA-256 was recorded and checked again before preprocessing. The range download does not establish the official MD5 of the **whole** 686,028,292-byte archive. All 30 members were acquired: **228,462,236 compressed payload bytes**, **452,176,704 extracted bytes**, five source recordings and five participants. Fifteen 2D camera sequences and fifteen matching 3D sequences were present. Across the 15 camera recordings there are **214,097 pose frame rows**; they are repeated views of only five physical recordings. No annotation row lacked an array, exceeded its sequence, or overlapped another row. Full member names, sizes, hashes and provenance are in ignored `data/raw/rehab26_viewangles/squat_landmarks/manifest.json`.

The smallest permitted matching RGB member was extracted from the official 8.4 GB ZIP by verified byte ranges: **151,227,730 bytes**, stored at `data/raw/rehab26_viewangles/rgb_sample/`, ZIP CRC `2c37cbf2`. The full RGB archive was not downloaded. The clip has **1080×1920** portrait frames at **30 FPS**; OpenCV reports 11,155 video frames versus 11,118 corresponding pose rows. The source [explains](https://zenodo.org/records/23018128) that pose sequences may stop before the trailing video frames. The last annotated squat frame in this recording is 11,032, inside both sequences.

## Coordinate and alignment verification

The [publisher's record](https://zenodo.org/records/23018128) calls 2D x/y “pixel coordinates,” which conflicts with the source arrays. Nine original RGB frames were decoded at their documented **zero-based** indices. Source landmarks were overlaid using `x × width`, `y × height`; the visible joints align with the person. Against Spotter's Pose Landmarker **Lite** on those identical frames, the median over nine frame-level median errors was **9.91 px** for this normalized interpretation, **1,037.69 px** if stored x/y were treated as literal pixels, and **192.66 px** if horizontally mirrored. On body joints, preserving source anatomical indices gave **9.97 px** median versus **127.92 px** after swapping left/right indices. The different source Pose **Full** and Spotter Tasks **Lite** estimators need not give identical coordinates. The sampled evidence supports **normalized unmirrored image x/y**, with origin at image top-left, x rightward and y downward. Source 2D z remains an original relative-depth value; source 3D is the publisher-described hip-centered world estimate in meters, not measured motion capture. Joint order comes from the original `joint_names.txt` and is not mirrored.

Only **one cam3 clip's** dimensions were measured. The 1080:1920 aspect ratio is used provisionally for all camera geometry because the cameras were synchronized iPhone recordings in the same setup; other individual clips were not inspected. Recheck their dimensions before making a definitive cross-camera geometry claim. Image x is multiplied by width/height before 2D angles/distances, equivalent to using pixels divided by image height. Raw image x/y and raw world coordinates stay separate. Source visibility is a confidence signal, not proof of an observed joint. For 2D features a point is valid only when all values are finite, visibility is at least **0.6**, and x/y fall within `[0,1]`; 3D validity uses finite coordinates and visibility. Out-of-frame points occur in the full recordings but **none of the annotated repetition frames** in this run were out of range. The sample overlays and per-frame comparison JSON are ignored under `reports/rehab26_squats/rgb_verification/`.

## Boundaries and versioned outputs

`Segmentation.txt` confirms 0-based, 30 FPS frame numbers and synchronized camera indexing, but does **not explicitly say** whether `last_frame` is inclusive. The pipeline provisionally uses `[first_frame,last_frame]` and records this convention in every index row and the manifest. All 554 original squat intervals have positive length and fit every matching camera sequence. Excluding the last frame instead would shorten each interval by **1/30 s**; for the median rep that is a **1.37%** duration difference. Boundary labels remain source annotations; no tracker has generated or changed them. This one-frame convention needs author clarification or independent frame review before boundary-sensitive evaluation.

Generated files under ignored `data/processed/rehab26_squats/`:

| File | Purpose |
| --- | --- |
| `index.csv` | One row per camera observation; source class, pseudonymous subject hash, physical rep ID shared across views, recording/camera/orientation, source interval, duration, raw member references, 96 numerical summary columns and validity rates. |
| `fixed_sequences.npz` | Representation B and C image sequences with masks, plus 19 temporal features with masks, each at 64 time points in the same index row order. |
| `manifest.json` | Schema `rehab26-squat-v1`, feature order, source hashes, license, FPS, aspect assumption, visibility and interpolation settings, shapes and class encoding. |
| `lopo_folds.json` | Five leave-one-participant-out folds with row indices and train/test source-class support. |

Representation **A** is the unchanged source 2D/3D `(frames,33,4)` arrays. `load_rep_with_masks()` slices a variable-length source rep and returns both original arrays plus 2D/3D joint masks. **B** subtracts the image hip midpoint frame by frame after correcting image aspect ratio. **C** divides these translated image coordinates by that frame's visible shoulder-to-hip length. It does not combine image and world units or rotate away useful viewpoint and lean. **D** is 19 projected geometric/temporal features: knee and hip angles, hip travel and hip-to-knee height, heel/toe geometry, frontal torso offset, knee/ankle separation, knee-to-ankle x displacement, torso inclination and knee angular velocities. These are candidate inputs, not labels or form thresholds; individual measurements can be invalid. **E** resamples B/C/D to 64 time positions for later temporal models. Interpolation occurs only across known gaps of **at most 0.2 s**; longer gaps retain `NaN` and a false mask. The original variable-length arrays remain available. Neither per-person nor population-level statistics are fitted here.

There are **554 unique physical reps, 1,662 camera observations and five independent people**. The classical matrix shape is **(1662, 96)**, with 95 per-feature min/max/mean/range/valid-ratio columns plus duration. The fixed feature tensor is **(1662, 64, 19)**; B/C are each **(1662, 64, 33, 2)**, each with an equal-shape mask. Source labels are six exclusive source instruction classes for this experiment. A source-correct rep does not establish independently reviewed *absence* of each named error, and no synthetic multilabel negatives were created. `ERR_KNEES_INSIDE` retains the original **ankle or knee inward** meaning. `ERR_KNEES_FORWARD` is retained only as a source-specific research class, never as a generic corrective or safety warning.

| Source class | Physical reps | Camera observations |
| --- | ---: | ---: |
| `CORRECT` | 276 | 828 |
| `ERR_SHALLOW_SQUAT` | 56 | 168 |
| `ERR_LIFTED_HEELS` | 56 | 168 |
| `ERR_TORSO_TO_SIDE` | 55 | 165 |
| `ERR_KNEES_INSIDE` | 56 | 168 |
| `ERR_KNEES_FORWARD` | 55 | 165 |

Per-person source-class support, shown without source names (columns are correct / shallow / heels / torso / inward / forward):

| Local alias | Counts | Total physical reps |
| --- | --- | ---: |
| P1 | 55 / 11 / 11 / 11 / 11 / 11 | 110 |
| P2 | 55 / 12 / 11 / 11 / 11 / 11 | 111 |
| P3 | 55 / 11 / 11 / 11 / 11 / 11 | 110 |
| P4 | 56 / 11 / 12 / 11 / 12 / 11 | 113 |
| P5 | 55 / 11 / 11 / 11 / 11 / 11 | 110 |

No camera observation was rejected. A missing feature remains `NaN` with a false mask: **95 of 1,662 observations** have at least one feature entirely unavailable, including 94 with unavailable knee-separation ratio. Those rows stay in the index for later train-fold-only imputation or exclusion decisions.

## Descriptive EDA, not a model result

`rehab26_eda.py` writes ignored `eda.json`, `overview.png`, `trajectory.png`, `quality_and_view.png`, and `feature_correlations.png`. The **all-participant** label-aware descriptions below are exploratory; because they reveal outer-fold labels, they must not be used to select final features or tune a model before leave-one-person-out evaluation.

- Inclusive-interval duration: median **2.43 s**, mean **2.52 s**, range **1.13–5.87 s**. Camera views duplicate the same rep duration.
- Mean 2D/3D per-joint valid fraction within annotated reps: **91.8%**; median observation-level 2D valid fraction **94.1%**. Mean valid fractions are **95.8%** for left knee angle, **99.2%** for left heel/toe geometry, and **91.6%** for knee separation. The mean is not a guarantee that every rep has a usable feature.
- Nominal front/oblique/side bins contain **453 / 1,007 / 202** camera observations. A projected left-knee range differs by a median **31.9°** between cam1 and cam3 of the same physical rep. The side-bin knee-separation feature has only **34.6%** mean validity because projected hip width often collapses. View is part of the learning problem.
- Across all views and people, median minimum left-knee angle is **143.7°** for the shallow source class versus **126.0°** for source-correct; median maximum hip drop is **0.241** versus **0.627** torso lengths. For lifted heels, median left heel/toe vertical-range is **0.305** versus **0.147**. In nominal front views, median minimum knee/hip separation is **0.81** for the inward source class versus **1.22** for source-correct. These are associations in this small, staged, view-dependent dataset, **not** validated discriminative performance or correctness rules.
- The same features vary substantially by person and view. For example, median projected knee range is **56.6° / 40.8° / 63.1°** across cam1/cam2/cam3. Correlations and all group medians are saved in ignored `eda.json` for exploratory inspection.

## Evaluation design and reproduction

The generated LOPO manifest holds out each participant in turn. Every recording, source rep and synchronized camera view of that person remains in the same fold. All five source classes occur for every person, but each named class has only about **11–12 physical examples per outer test person**. A later model must fit imputers, scalers, feature selection and any resampling **within training people only**, and use participant-grouped inner validation if tuning. A random frame/rep split would leak the same person's motion and the same physical rep across views. Five people permit an exploratory comparison, not credible production or external validation. Future experiments should compare all supported views, side/front subsets and view-generalization separately; class-specific view suitability matters.

From the repository root in PowerShell, with the existing Python 3.12 environment and licensed local data:

```powershell
.\.venv\Scripts\python.exe -m dataset_audit.rehab26_download
.\.venv\Scripts\python.exe -m dataset_audit.rehab26_acquire --inspect
.\.venv\Scripts\python.exe -m dataset_audit.rehab26_acquire
.\.venv\Scripts\python.exe -m dataset_audit.rehab26_rgb --inspect
.\.venv\Scripts\python.exe -m dataset_audit.rehab26_rgb
.\.venv\Scripts\python.exe -m dataset_audit.rehab26_verify_rgb
.\.venv\Scripts\python.exe -m dataset_audit.rehab26_prepare
.\.venv\Scripts\python.exe -m dataset_audit.rehab26_eda
.\.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider --basetemp=.test_tmp
.\.venv\Scripts\python.exe -m pip check
```

The acquisition reuses CRC-verified local pose members and resumes a stored RGB member's partial transfer. Processed data can be regenerated from verified raw files. `load_feature_matrix()` yields numerical **X**, original source-class **y**, and participant groups; `load_fixed_sequences()` yields masked temporal arrays; `load_rep_with_masks()` yields original variable-length pose arrays. A **feature matrix** is one row of numbers per camera observation. A **sequence** retains the order of frames within a rep, which matters for timing and movement shape. A **validity mask** tells a later model which numbers are observed and which are missing; replacing unknowns with zero would invent a measurement. A **grouped split** protects evaluation from repeated people and synchronized views. The next phase may train source-class baselines under these folds, but this phase has not done so.

Actual verification on 2026-12-06: full `pytest tests` run with the repository `.venv` and `--basetemp=.test_tmp` **123 passed**; `python -m pip check` reported **no broken requirements**; `git diff --check` passed (only Windows line-ending notices). The raw RGB clip, processed index and EDA JSON were confirmed ignored by Git; `git ls-files data reports models` lists only `models/.gitkeep`. An initial sandboxed pytest run could not create/clean Windows temporary directories (`WinError 5`); the approved outside-sandbox rerun passed. No webcam test or model training was performed.

Remaining checks: confirm source end-frame convention with the authors; verify dimensions and pose alignment on other cameras; review class definitions and staged-vs-natural movement transfer; obtain more independent people and an external dataset. The prepared dataset is ready for an **exploratory six-class participant-grouped benchmark**, not independent multilabel error detection or user feedback.
