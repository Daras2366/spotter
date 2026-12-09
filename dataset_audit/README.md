# Dataset audit and source preparation

The [Phase 8B.2 report](phase8b2.md) and [source registry](phase8b2_registry.json) record early mistake-specific acquisition and contrasts. The [Phase 8B.7 ALEX audit](phase8b7.md) records the local labels and poses; [Phase 8B.8](../squat_errors/phase8b8.md) records later private exploratory training and its unresolved rights and participant limits.

This folder is separate from the live webcam pipeline. `inventory.json` is the reusable source inventory. Every dataset field has a `confirmed`, `unverified`, or `unavailable` status. An unverified field must not become a training assumption. Source links are stored per dataset.

The [Phase 7 specific-error inventory](specific_errors.json) updates Fitness-AQA, EC3D, QEVD and Multi-View Fitness using author/publisher sources. It records exact EC3D squat instruction counts, expert-label and access distinctions, bodyweight-versus-weighted variant mismatch, and unresolved permissions. See the [binary form benchmark guide](../form/README.md) for the decision gate. No new dataset archive was downloaded for this audit.

The [Phase 8A public-source recheck](phase8a.md) records current evidence, unresolved dataset rights and schema questions, local access status, and separate Phase 8B/8C decisions. The [annotation contract](../annotations/README.md) uses only synthetic examples; it is not dataset ground truth.

The [Phase 8A.2 REHAB26 acquisition report](phase8a2.md) supersedes the historical “no real named-error data” status for that **specific** public source: original small annotations and three pose arrays were verified locally. It retains the unresolved target-definition and five-participant limitations. The [source-to-canonical mapping](rehab26_label_mapping.json) is provisional and does not alter the v1 human annotation contract.

The [Phase 8A.3 squat preparation report](phase8a3.md) records complete authorized squat landmark acquisition, one verified RGB coordinate sample, versioned source-class rep data, masked representations, descriptive EDA, and participant-grouped fold design. Its multiclass source labels remain separate from the proposed independently reviewed annotation contract. No model was trained in Phase 8A.3.

## Reproduce the accessible annotation audit

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m dataset_audit.download_metadata
.\.venv\Scripts\python.exe -m dataset_audit.eda_rehab
.\.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider --basetemp=.test_tmp
```

`download_metadata.py` allows only three small REHAB24-6 files from the [official Zenodo record](https://zenodo.org/records/13305826), rejects files over 1 MB, and checks the source MD5 values. Source annotations remain untouched under ignored `data/raw/rehab24_6/`. `rehab.py` validates the semicolon-delimited table and adds exercise names and duration. Source frame intervals include both endpoints, so duration in seconds is `(last_frame - first_frame + 1) / 30`. `eda_rehab.py` writes an ignored JSON summary and stacked class-count chart under `reports/rehab24_6/`. No videos, 2D/3D joint archives, or model weights are downloaded.

## Observed EDA (REHAB24-6 Segmentation.csv)

The source table contains **1,072 repetition rows, 10 people, 65 recordings, and zero duplicate `(video_id, repetition_number)` keys**. Required columns have no missing values. `exercise_subtype` is blank for 510 rows; it is optional and blank where a side-specific subtype is not applicable. The table contains no named mistake category. It reports binary correctness and separate motion-capture quality metadata. These numbers are annotation counts, not pose-estimation success rates.

| Exercise | Reps | People | Correct | Incorrect | Median duration (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Arm abduction | 178 | 9 | 90 | 88 | 4.83 |
| Arm VW | 208 | 9 | 94 | 114 | 4.83 |
| Table push-up | 107 | 10 | 52 | 55 | 3.50 |
| Leg abduction | 210 | 9 | 120 | 90 | 2.87 |
| Leg lunge | 174 | 8 | 78 | 96 | 3.33 |
| Squat | 195 | 9 | 134 | 61 | 3.20 |

The squat subset has 9 recordings, 98 Camera17 front-view and 97 half-profile repetitions. Its median interval is 3.20 seconds (min 1.83, max 5.33). Correct:incorrect is 134:61, about 2.20:1. Per-person imbalance is stronger: person 2 has 21 correct and 1 incorrect, while people 3, 5, 6 and 7 are near balanced. Four squat reps are flagged for erroneous motion capture; 65 have some extra person visible in Camera17. Camera18 is orthogonal, so front Camera17 generally means side Camera18. The actual visibility and MediaPipe landmark quality of either view remain **unverified** until permitted videos are inspected.

## What the audit means for ML

**Exploratory data analysis (EDA)** checks sample counts, labels, durations, missing values, duplicates and participant/view balance before choosing a model. Annotation types matter: MM-Fit has set-level counts; REHAB24-6 and Fit3D provide per-rep intervals; Multi-View Fitness provides video-level good/bad labels; Fitness-AQA and EC3D provide named error labels. Those labels cannot be treated as interchangeable. A binary incorrect label cannot be converted into a specific error by angle thresholds.

**Class imbalance** means a model can look accurate while favoring the common class. Report per-class precision/recall and confusion matrices, not only overall accuracy. **Participant-level splits** keep every sample from one person in only one split. Splitting individual frames or reps randomly leaks a person's clothing, proportions, room, camera setup and repeated motion into both training and test sets. For multiple views, keep all views of the same recording together. Make the split before extracting overlapping windows. Also avoid counting the three equivalent Multi-View Fitness folder layouts as independent examples.

## Pilot recommendation and access limits

Start with a **REHAB24-6 squat repetition-boundary pilot** once a small, approved video sample is available. The publicly accessible interval labels, subject IDs, 30 FPS metadata and 195 squat repetitions give a defensible first offline segmentation target. This pilot does **not** yet train curl counting, shoulder presses or a specific-error classifier. The current Phase 3 curl tracker remains an experimental baseline, not ground truth. REHAB24-6 is limited to noncommercial research under its [record and CC BY-NC 4.0 terms](https://zenodo.org/records/13305826).

The other candidates have material blockers: MM-Fit has set counts without individual boundaries or quality labels; Fit3D has rep intervals but restrictive research terms and exact relevant variants unverified; QEVD has potentially useful fine-grained attributes but its exact class list/schema and research access need checking; Multi-View Fitness exactly matches all three Spotter exercise families but offers video-level good/bad only and duplicate folder layouts; Fitness-AQA has expert named errors but requires an access request and its press uses a different implement; EC3D has named squat errors but only four participants and an unverified data-use license. See `inventory.json` for field-by-field evidence status.

## Phase 5 implementation plan (plan only)

1. After confirming permitted access to a **small** REHAB24-6 video sample, add an offline source adapter that reads original video timestamps, frame indices, camera orientation, subject ID and original annotation rows. Do not infer labels from the existing tracker.
2. Reuse the existing `PoseDetector` and feature utilities for offline frames, without changing webcam behavior. Reset temporal state between clips and handle missing poses with explicit validity masks.
3. Align pose/feature rows to source rep intervals by original frame index and video ID; check off-by-one boundaries and camera synchronization. Preserve raw source annotations and provenance.
4. Split by participant **before** making overlapping windows or normalization statistics. Keep all views of a recording in the same split. Report class/view balance and pose-coverage by split.
5. Produce a small versioned feature-table schema and visual spot checks of alignment. Establish a reproducible, evaluated baseline only in a later training phase. No classifier, new correctness labels or model training belongs in Phase 5's initial offline pipeline.

## Official sources

- [MM-Fit site](https://mmfit.github.io/) and [paper](https://vradu.uk/publications/UbiComp2020.pdf)
- [REHAB24-6 record and annotation schema](https://zenodo.org/records/13305826)
- [Fit3D dataset](https://fit3d.imar.ro/fit3d) and [license](https://fit3d.imar.ro/legal)
- [QEVD overview](https://www.qualcomm.com/developer/software/qevd-dataset) and [downloads](https://www.qualcomm.com/developer/software/qevd-dataset/downloads)
- [Multi-View Fitness v3](https://data.mendeley.com/datasets/kgbb3yn47p/3)
- [Fitness-AQA repository](https://github.com/ParitoshParmar/Fitness-AQA) and [paper](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136980104.pdf)
- [EC3D paper](https://openaccess.thecvf.com/content/ACCV2022/papers/Zhao_3D_Pose_Based_Feedback_For_Physical_Exercises_ACCV_2022_paper.pdf) and [repository](https://github.com/Jacoo-Zhao/3D-Pose-Based-Feedback-For-Physical-Exercises)
