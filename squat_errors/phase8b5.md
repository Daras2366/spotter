# Phase 8B.5: pose-estimator domain shift

Research only. REHAB26-ViewAngles permits academic/nonprofit **noncommercial** research and requires attribution; source videos, per-person results and extracted poses stay Git-ignored. The historical depth XGBoost (positive F1 0.681) and heel Random Forest (positive F1 0.857), their features and thresholds were **not retrained or tuned**.

## What the source estimator actually specifies

The [REHAB26 record](https://zenodo.org/records/23018128) states **MediaPipe Pose v0.10.20, Full model**, 33 landmarks, and that source row *i* corresponds to video frame *i*. The [paper](https://arxiv.org/html/2609.35726) links the Tasks Pose Landmarker page, but neither source publishes pose-extraction code or constructor options. Thus the exact API, smoothing, tracking, confidence thresholds and frame preprocessing are **unverified**. “Full” does not prove that legacy `mp.solutions.pose.Pose(model_complexity=1)` and Tasks `pose_landmarker_full.task` are identical. An isolated Python 3.12 environment successfully ran MediaPipe 0.10.20 Solutions Pose Full with documented **assumed defaults**: video tracking, smoothing on and 0.5 detection/tracking confidence. The main Spotter `.venv` stayed on MediaPipe 1.2.3 and Tasks API. The Tasks Full bundle was downloaded from the [model linked by Google's documentation](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker?tab=Python); local SHA-256 is `4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad`.

## Matched local comparison

The existing 1080×1920, 30 FPS `ex6_Vasil_cam3.mp4` and its original source pose rows supplied **all 15 Phase 8B.2 quality-eligible nominal side repetitions** in that recording: **843 annotated frames**. Local RGB overlay checks established that the stored source x/y are normalized image coordinates, despite the record calling them pixels; comparison distances multiply x/y by width/height. For each candidate, frame *i* was decoded and compared with source row *i*. Each estimator was reset at each supplied repetition start; the source's continuous-recording tracking history is unknown. All 15 candidates and source poses detected a person on every annotated frame. For each contrast, 13 reps had a relevant source class and all 13 were assessable. The frozen models include this participant in training, so category comparisons measure *estimator compatibility*, not external F1 or generalization.

| Estimator | Median paired body-joint error | Left knee valid | Left heel/toe feature difference | Median depth / heel score change | Depth / heel category changes vs source | Processing 843 frames |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original source rows | Reference | 76.4% | Reference | Reference | Reference | Already supplied |
| Tasks Lite, current default | 13.31 px | 2.3% | 0.168 foot lengths | 0.015 / 0.703 | 4 / 10 of 13 | 38.2 s |
| Tasks Full | 6.82 px | 59.3% | 0.038 foot lengths | 0.002 / 0.156 | **0 / 1 of 13** | 41.7 s |
| Legacy Solutions Full 0.10.20, assumed defaults | **5.36 px** | 59.7% | **0.029** foot lengths | 0.006 / 0.236 | **0 / 1 of 13** | **34.1 s** |

The right knee feature was valid in 100% of these source and candidate frames. Source left heel/toe validity was 100%; Lite, Tasks Full and Legacy Full yielded 95.6%, 97.4% and 97.8%. Tasks Full's median right-knee-angle difference was **3.59°** and right heel/toe difference **0.043 foot lengths**; Legacy Full yielded **3.59°** and **0.036**. “Foot lengths” here means the existing dimensionless heel-to-toe normalization, not a physical foot measurement. Timings include 15 detector resets and frame seeking, so they are not continuous-video throughput benchmarks. The ignored `reports/phase8b5/comparison.json` retains individual feature and prediction pairs.

**Recommendation: Tasks Full for the next research video checks.** It kept the source depth categories on all 13 applicable reps and changed one source-correct heel result, versus Lite's four depth and ten heel changes. Legacy Full was closer in pixels and foot geometry but changed one heel result too; Tasks Full had smaller median classifier-score shifts and works in the existing environment. These are single-recording observations, not proof of generalization. One remaining Tasks Full heel change was a source `CORRECT` score of 0.216 becoming 0.559, just above the frozen 0.55 threshold. No threshold was adjusted to repair it. Tasks Full still had materially different feature validity and heel geometry, so **training landmarks should be regenerated with the chosen estimator before claiming training-serving consistency**. The exact original source API remains unresolved.

## Offline video command

`video_test.py` now accepts `--pose-estimator lite|tasks_full|legacy_full`; **lite remains the default**, preserving Phase 8B.4 behavior. The webcam and curl tracker are unchanged. Use a private copy of the [header-only template](external_annotations_template.csv), with one manually reviewed `[start_s,end_s)` interval per repetition, `video_id` equal to the video stem, and `camera_view=side`. The research CLI requires 30 FPS and reports `unable_to_assess` on an unsupported view or insufficient required landmarks.

```powershell
Copy-Item squat_errors/external_annotations_template.csv reports/phase8b5/my_reps.csv
# Fill the private CSV with your video ID and reviewed repetition intervals.
.\.venv\Scripts\python.exe -m squat_errors.video_test --video "C:\path\to\my_squats.mp4" --view side --reps reports/phase8b5/my_reps.csv --pose-estimator tasks_full --output reports/phase8b5/my_predictions.json
```

This CLI was smoke-tested with both Full alternatives on one source-correct interval; each returned `CORRECT` for both fixed contrasts. This is not an independent test on a new person. Output scores are uncalibrated source-class comparisons, not approved coaching feedback.

## Exact acquisition needed for consistent retraining

The two side-view source contrasts use **10** squat recordings: cam1 and cam3 for each of five source participants. The other five cam2 views contain no eligible rows under the unchanged nominal side-view gate. The official archive's ZIP64 directory was read by byte range to verify member sizes; **no additional video was downloaded**. One file is already local. The nine missing files below total **1,705,607,628 bytes (1.59 GiB)** compressed and extracted (ZIP method 0). Acquiring all 10, including the existing file, is 1,856,835,358 bytes.

| Official ZIP member | Bytes | Local status |
| --- | ---: | --- |
| `videos/ex6/ex6_Vasil_cam3.mp4` | 151,227,730 | Present, CRC verified |
| `videos/ex6/ex6_Vasil_cam1.mp4` | 157,412,258 | Missing |
| `videos/ex6/ex6_Terka_cam1.mp4` | 166,487,709 | Missing |
| `videos/ex6/ex6_Terka_cam3.mp4` | 151,858,846 | Missing |
| `videos/ex6/ex6_Petra_cam1.mp4` | 185,535,144 | Missing |
| `videos/ex6/ex6_Petra_cam3.mp4` | 168,171,350 | Missing |
| `videos/ex6/ex6_Mima_cam1.mp4` | 214,682,133 | Missing |
| `videos/ex6/ex6_Mima_cam3.mp4` | 189,496,395 | Missing |
| `videos/ex6/ex6_Honza_cam1.mp4` | 246,239,707 | Missing |
| `videos/ex6/ex6_Honza_cam3.mp4` | 225,724,086 | Missing |

These nine files are needed only for a future Tasks Full re-extraction of the unchanged 141 distinct eligible side-view repetitions (101 source-correct plus 20 shallow plus 20 lifted-heels). They would permit participant-grouped **retraining and reevaluation**, not automatically validate the labels or model. Download requires explicit user approval. The wider six-class or multi-view dataset would require other files and a separate scope decision.

## Reproduce this comparison

With the existing licensed RGB clip and source annotations in ignored `data/`, run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m venv data/venv_pose_legacy
data\venv_pose_legacy\Scripts\python.exe -m pip install mediapipe==0.10.20
# Place Google's linked Pose Landmarker Full task bundle at models/pose_landmarker_full.task.
.\.venv\Scripts\python.exe -m squat_errors.estimator_compare
.\.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider --basetemp=.test_tmp
.\.venv\Scripts\python.exe -m pip check
git diff --check
```

The comparison caches only landmark arrays in ignored `reports/phase8b5/` and verifies the Tasks model hash and repetition intervals before reuse. The isolated legacy environment is under ignored `data/`. No source videos or model files are committed.
