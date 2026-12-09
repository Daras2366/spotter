# Phase 8A.2: acquired squat annotations and feasibility (2026-12-06)

This report records **actual local files and parsed source rows**, unlike the earlier [public-source audit](phase8a.md). It does not approve a model target or train a classifier. The original source files and participant-level reports remain Git-ignored.

## Primary source, rights and acquisition

[REHAB26-ViewAngles Zenodo record 23018128](https://zenodo.org/records/23018128) resolves to the dataset described by [arXiv:2609.35726](https://arxiv.org/abs/2609.35726). The record calls this version **v1**, published **2026-09-28**; the API has record ID 23018128 and `cc-by-nc-4.0` but no populated `metadata.version`. The record permits academic/non-profit, noncommercial research and asks for commercial-use contact. It lists 45 RGB recordings at 30 FPS: three exercises, five people, three synchronized cameras. Its `videos.zip` is **8,433,934,055 bytes** and `jointSequences-mediapipe.zip` is **686,028,292 bytes**. Neither full archive was downloaded. The official [record API](https://zenodo.org/api/records/23018128) supplied exact metadata and MD5 hashes.

Four public original files were downloaded into ignored `data/raw/rehab26_viewangles/` by `rehab26_download.py` and checked against API size and MD5:

| Original file | Bytes | Official and verified MD5 |
| --- | ---: | --- |
| `Segmentation.csv` | 83,334 | `3d1cf6b552f60ef03eb8f5db977c139f` |
| `Segmentation.txt` | 2,019 | `502475f709390d96b599da65fa45ffd3` |
| `Error_types.csv` | 934 | `2f89da48c2c26b4868a59deaa4fb3ed9` |
| `joint_names.txt` | 511 | `2d6999cedf3775d3e9dded2e87b8d035` |

The pose ZIP answered a 64 KB `206 Partial Content` directory request. `rehab26_sample.py` fetched **three allowlisted individual squat arrays, 18,203,956 compressed bytes combined**, verified each ZIP CRC, and saved them in ignored `data/raw/rehab26_viewangles/sample_landmarks/`. This did **not** require the 686 MB archive. Actual extracted files:

| File | Extracted bytes | SHA-256 | Shape |
| --- | ---: | --- | --- |
| Sample B, cam1 2D | 11,815,712 | `95da7a01c9cf2450b74a2a7e3024d4fb12756f0bc5539a6863ca6a916c275efc` | `(11189,33,4)` |
| Sample B, cam1 3D | 11,815,712 | `b5f140467d86edf0121ec05d62c2d6646a223e3751862977ede9ef5edd2b6b8f` | `(11189,33,4)` |
| Sample A, cam3 2D | 12,692,192 | `ce74694cfa4c1150bb24a180da01fbf01ae6ad065cbf037d902e27515d2b4d38` | `(12019,33,4)` |

The full archive MD5 cannot be claimed from these slices; the individual ZIP CRCs, local SHA-256s and original file IDs are in ignored `sample_manifest.json`. The `joint_names.txt` file confirms standard 33-joint MediaPipe anatomical indexing. The record says the arrays came from MediaPipe Pose **v0.10.20 Full**, not Spotter's Tasks Pose Landmarker **Lite**; both use 33 joints, but estimator, confidence and feature distributions may differ. Arrays are `float64`, `(frames,33,4)` as x/y/z/visibility, unfiltered, unsmoothed. The record describes 2D x/y as **pixel coordinates**, yet inspected 2D x ranges are about `-0.22..0.84` and y ranges `0..1.17`, suggesting normalized values. This is a **source-documentation/value conflict**. Do not multiply by image dimensions or combine with Spotter Phase 5 features until checked against an approved RGB frame. The 3D array is described as hip-centered world coordinates in meters; no mocap ground truth is implied. Sample B's 2D and 3D arrays have identical frame counts; all three arrays are finite, but many landmarks have visibility below 0.6 and a small fraction of 2D joints lie outside 0..1. Finite values therefore do not mean usable joints.

The source `Segmentation.txt` explicitly says **0-based frame numbers**, **30 FPS**, and that synchronized cam1/2/3 use the same frame number; source row `i` corresponds to pose row `i`. All annotations fit within the inspected arrays: sample B's last annotated frame is 11032 of 11189 rows, and sample A's is 11893 of 12019. Both sampled people have source-correct and named-error squat reps. The file says first/last frame but **does not explicitly state whether the last frame is inclusive**. Duration statistics below assume it is inclusive and are marked conditional; no synthetic boundary is generated.

## Actual annotation inventory

`Segmentation.csv` has **1,665 physical repetition rows**: arm abduction 556, squat **554**, shoulder extension 555. Squats have **five source participants, five long recordings, 276 correct and 278 incorrect physical reps**. Each physical squat is observed by **three synchronized cameras**, giving **1,662 camera observations**, not 1,662 independent reps. Within each recording, `person_orientation` changes; nominal angles derive from cam1 `-o`, cam2 `45-o`, cam3 `90-o`. Across squat observations, 453 are nominal front (within 15 degrees), 202 side (at least 75 degrees), and 1007 oblique. These bins are an audit convention, not reviewer-assessed view quality. There are zero missing required source fields, zero duplicate `(video_id, orientation, repetition_number)` IDs, zero overlapping source intervals and zero incorrect squat reps lacking a primary error code. **All 554 squat `additional_errors` cells are blank**; source format permits comma-separated additional observed errors, and the parser supports them. The median duration is **2.43 seconds**, conditional on inclusive last frame (range 1.13–5.87 s).

| Source code and original definition | Canonical candidate | Unique positive reps | Explicit per-error negatives | Unknown or not independently assessed | Positive people |
| --- | --- | ---: | ---: | ---: | ---: |
| `ERR_KNEES_INSIDE`: ankle or knee moves inside | unmapped; broader than knees inward | 56 | 0 | 498 | 5 |
| `ERR_TORSO_TO_SIDE`: torso tilted to side | provisional `lateral_torso_lean` | 55 | 0 | 499 | 5 |
| `ERR_SHALLOW_SQUAT`: too shallow squat | provisional `insufficient_depth` | 56 | 0 | 498 | 5 |
| `ERR_KNEES_FORWARD`: knees in front of toes | excluded from generic warning | 55 | 0 | 499 | 5 |
| `ERR_LIFTED_HEELS`: lifted heels | provisional `heel_lift` | 56 | 0 | 498 | 5 |

**Explicit negative participants: zero for every named code.** The 276 globally source-correct squats are recorded separately as potential controls, but the source does not provide a per-error absent field. Other intended-error classes are likewise **not** automatically negative for a target error. Trainer/source-author review must establish an absence policy before multilabel training or evaluation. The source says `ERR_KNEES_INSIDE` covers ankle **or** knee movement, so it cannot silently map to `knees_inward`. `ERR_KNEES_FORWARD` preserves source provenance but is not a generic flaw or safety warning. All five primary source categories are intended execution errors; the squat rows do not contain independently observed additional-error labels. Error co-occurrence count is zero in these rows, not evidence that co-occurrence is impossible.

Per-person counts and positive support, exact orientation distribution, CSV support table, a proposed **five-fold leave-one-person-out group manifest**, and a class-count plot are local under `reports/rehab26_viewangles/`. Every recording, camera and derived segment from a person must stay in one fold. The proposal is exploratory only: five people and no verified per-error negatives cannot support a reliable generalization claim. No future external test people are represented in this dataset. Keep REHAB24-6 and REHAB26 as distinct domains even if an exercise ID is shared.

## Source mapping and model readiness

[`rehab26_label_mapping.json`](rehab26_label_mapping.json) keeps every original code/definition and a separate provisional canonical mapping, view, rehabilitation variant, intended-vs-observed annotation basis, absence policy and training/evaluation suitability. None of the five codes is marked trainable now. The first *possible* exploratory targets are **shallow squat** and **lifted heels**, because their source text is narrower than the ambiguous inward-knee code and 55–56 positive reps from five people are available. Both still lack explicit per-error negatives, reviewed visual agreement, an accepted image-coordinate interpretation and exercise-variant transfer evidence. A **six-way source-instruction experiment** (correct plus five intended errors) could be explored after those checks because the source supplies exclusive intended classes; it would **not** establish independently observed multilabel errors or reliable generalization. **No target is ready for reliable specific-error training.**

## Secondary access decisions (public-source checks only)

| Source | Current finding | Decision |
| --- | --- | --- |
| [Waseda/Ogata squat paper](https://esslab.jp/~ess/publications/OgataCVPRW2019.pdf) | Multiple-Individual subset reports **599 ten-second videos** from **14 people**, with video-level multilabel squat categories; each video has roughly **3–5 squats**, so no individual-rep label follows. Single-Individual and Background-Change are the same 2,001 videos with different splits; the YouTube subset overlaps the multi-individual collection. The cited [original dataset page](https://hi.cs.waseda.ac.jp/~ogata/Dataset.html) did not open in this check. | **Access/rights unresolved.** Seek author-hosted files and data terms; do not count clip labels as per-rep labels. |
| [EC3D author repository](https://github.com/Jacoo-Zhao/3D-Pose-Based-Feedback-For-Physical-Exercises) | Public link to 25-joint 3D pickles; paper gives 132 squat sequences from four subjects. No explicit **data** license verified in the author materials. | **License unresolved**; no pickle downloaded or executed. Request rights and joint table. |
| [FLEX-AQA repository](https://github.com/xinchen03/FLEX_AQA_Dataset) | Describes 20 weight-loaded exercises, 38 subjects and expert structured annotations. It says dataset access needs a reviewed request for academic, noncommercial use. Exact bodyweight squat variant, per-error support and smaller subset availability are not verified. | **Access request required**; weighted-domain mismatch possible. |
| [Fitness-AQA](https://github.com/ParitoshParmar/Fitness-AQA) | Request form and noncommercial terms; weighted back squat differs from bodyweight squat. | **Access request required**; possible auxiliary domain only after rights/schema check. |
| [FitAQA annotations](https://huggingface.co/datasets/Kelly0510/FitAQA) | Public test-set schema includes `dataset`, `video_name`, SHA-256, `action_name`, `form_error`; card describes temporal grounding. The public repository file listing has small Parquet annotation files, but exact squat row count and participant IDs were **not parsed**. Annotation files are Apache-2.0; the card says source-video rights are separate. | **Available pending small metadata acquisition**; a benchmark test set used for development is no longer untouched evaluation. Do not treat its labels as independent per-rep truth without inspection. |
| [Zenodo Squat Dataset](https://zenodo.org/records/17558630) | Publisher description reports side-view still images `Good`, `Bad Back`, `Bad Heel`; archive about 824 MB. Participant IDs, image duplicates and annotation method unverified. | **Static-image lead only**; no rep segmentation or temporal form labels. |
| [CFRep repository](https://github.com/lc-leonardo/CFRep) | Author reports 270 air-squat reps, eight people, three views, judge-reviewed valid/invalid decisions under competition rules. | **Supplementary rep-validity lead**, not named-error truth. License and downloadable file layout need checking. |

### Access-request drafts (not sent)

**Waseda/Ogata:** “I am studying participant-grouped squat form assessment for noncommercial research. Is the Multiple Individual subset still available through an official author-hosted route? Please share its data license, video/annotation schema, participant IDs, whether clips overlap other subsets, and whether per-repetition error intervals exist. May we extract pose features and retain a local research model?”

**EC3D:** “May we use EC3D for noncommercial research, download the pose/RGB files, extract derived features, and publish only aggregate results or model weights? Please provide the dataset license, 25-joint index/units convention, subject/sequence identifiers, and whether RGB videos are included. We will not redistribute source recordings.”

**FLEX-AQA/Fitness-AQA:** “Please advise the formal research access procedure and terms for a small squat subset. Are bodyweight squats included, and are named errors reviewed at clip or repetition level with participant IDs? May derived pose features and locally trained weights be retained or shared? We will keep the source variant and rights attached to every example.”

## Reproduce and remaining acquisition gate

Run from the repository root in the existing Python 3.12 `.venv`:

```powershell
.\.venv\Scripts\python.exe -m dataset_audit.rehab26_download
.\.venv\Scripts\python.exe -m dataset_audit.rehab26_sample
.\.venv\Scripts\python.exe -m dataset_audit.rehab26_report
.\.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider --basetemp=.test_tmp
.\.venv\Scripts\python.exe -m pip check
```

The downloader fetches only four files under 1 MB each, pins record ID/license, checks API size/MD5, uses timeouts/retries and reuses verified local files. The sample script uses only three allowlisted ZIP members, checks HTTP `206`, member sizes, ZIP CRC and existing-file validity. Full archives are **not needed for this phase**. If a future study requires all 33-joint arrays, the **686,028,292-byte ZIP** needs at least that much download space plus extraction space; the **8,433,934,055-byte video ZIP** needs roughly 8.4 GB plus extracted MP4 space. Request approval before either complete download. Individual RGB members may also be range-accessible but were not probed or downloaded here; an approved tiny MP4 is the next way to resolve the 2D coordinate conflict.

**Next gate:** review the source label policy and sample evidence, obtain permission for a tiny RGB frame or clip, reconcile 2D units with the frame, and ask a qualified reviewer which source-correct reps can count as explicit negatives for each narrow target. Do not train until that review. This phase did not alter webcam, curl tracking, historical benchmarks or runtime integration.
