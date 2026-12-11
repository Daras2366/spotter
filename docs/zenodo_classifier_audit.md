# Zenodo static back and heel classifier audit

This audit uses the existing 3,806-image Zenodo archive, frozen manifest, cached Lite poses and 118-column features. It does not change live inference or saved models. The target is the source folder (`Good`, `Bad Back`, `Bad Heel`), not an independently adjudicated biomechanical error. The often-quoted approximately 0.99 **macro F1 applies to `Bad Back` versus `Good` only**; the frozen `Bad Heel` versus `Good` result is 0.892.

## Identity, split, and leakage checks

- The ZIP provides no participant IDs, recording IDs, timestamps, or annotation protocol. Names are class-local counters, so matching numbers across folders or partitions are not evidence of a shared recording. The contact sheet shows repeated people and rooms across categories, but it cannot establish which individuals appear on both sides of the source train/test partition.
- SHA-256 found **zero exact duplicate images** in the archive. Across source train/test there are **zero dHash pairs** with Hamming distance at most 4, 6, 8, 10, or 12; the nearest cross-partition pair is 15 bits apart. This excludes close whole-image duplicates under that hash, not shared people, outfits, rooms, or recordings with different poses/crops. Perceptual hashes can miss such overlap.
- The original label-blind dHash-4 graph has 29 connected components (largest 631 images), including 8 mixed-label components. The source test contains 969 images in 5 components; after pose eligibility, each binary task has only **3 test components**. A stricter dHash-8 graph has 13 components overall, 10 on the source development partition, with **no component crossing source train/test**. Its largest components contain 631, 580, 573, and 561 images. Raising the distance to 12 still produces no cross-partition component. Components are visual/source proxies, not reliable participant IDs.
- Cached masked-border descriptors were also inspected. The closest descriptor pairs across the source boundary visibly show **different people and rooms** in the private contact sheet; the descriptor can retain body pixels and is not suitable as an identity key. Background or participant independence of the source split remains **unverified**. A fixed-border-only logistic model previously achieved three-class macro F1 0.176 on source test, so that particular coarse background cue did not generalize; it does not rule out other source shortcuts.
- Folder counts are Good 1,311, Bad Back 1,322, Bad Heel 1,173. Source test counts are 310/338/321 respectively. The pose gate accepts 1,248/1,179/1,170 images respectively; it rejects 143 Bad Back images, versus 63 Good and 3 Bad Heel. This class-dependent missingness is a possible shortcut and changes assessment coverage. Four image dimensions also have different class mixtures. No folder name, filename, split flag, image hash, or class label is directly passed to the classifier.

## Frozen versus stricter exploratory evaluation

Both rows below use the **same fixed XGBoost architecture and 0.5 decision threshold** and the cached feature extractor. Confusions are `[[Good→Good, Good→Bad], [Bad→Good, Bad→Bad]]`. The original row fits on source train plus validation and evaluates the frozen source test. The dHash-8 row makes leave-one-component-out predictions on eligible **source-train** images only, refitting the fixed classifier for each fold; it does not select a new model or touch production artifacts. These are different source populations, so score differences are not measured improvements.

| Source-folder task and protocol | Eligible images / held-out groups | Macro F1 | Confusion |
| --- | ---: | ---: | --- |
| Back, original source test / dHash-4 isolation | 580 / 3 | **0.990** | `[[306,0],[6,268]]` |
| Back, dHash-8 leave-one-group-out on source train | 1,847 / 9 | **0.995** | `[[940,2],[8,897]]` |
| Heel, original source test / dHash-4 isolation | 626 / 3 | **0.892** | `[[253,53],[14,306]]` |
| Heel, dHash-8 leave-one-group-out on source train | 1,792 / 8 | **0.903** | `[[798,144],[30,820]]` |

The stricter heel predictions include **127 of 144 false positives** from one 252-image Good-only component. That concentration shows why pooled image F1 overstates independent evidence. Several held-out components contain only one class, so per-component F1 is not meaningful there; the pooled confusion includes every eligible held-out image. Neither protocol estimates performance on new participants or independently labeled heel lifts. We did not tune the grouping distance or decision threshold on these scores.

## What the features measure

Training and source-test extraction are identical: one MediaPipe Tasks Lite IMAGE-mode pose per JPEG, longest side at most 1,024 pixels, in-frame landmark visibility at least 0.6, then the same `static_features` function. The 118 ordered columns contain 19 projected 2D angles/distances, 66 hip-centered torso-scaled coordinates, and 33 visibility values. Image x is aspect-corrected by width/height. Missing values remain NaN until the imputer is fit on training rows within each fold; the scaler, where used, is likewise training-only. The model artifact checks the feature order. This audit found no direct train/test preprocessing mismatch or explicit target-column leakage. Live VIDEO-mode pose tracking and image compression still differ from this source-image protocol.

The saved **back** XGBoost assigns approximately 96% of its normalized feature importance to the vertical coordinates of facial landmarks 9, 5, 10, 8, and 0. Torso inclination receives about 0.4%. This is evidence that the classifier distinguishes head/face position in these staged images; feature importance does not prove a causal shortcut. MediaPipe's 33 surface landmarks do not measure lumbar curvature. A previous three-class post-hoc check fell from 0.918 macro F1 with all features to 0.864 without face joints and 0.796 with only geometry. Consequently the high `Bad Back` source score does **not** validate a general back-posture warning or distinguish normal forward lean from spinal rounding.

The saved **heel** XGBoost gives about 61% combined normalized importance to projected heel-to-toe vertical displacement on the two sides, plus weight to toe/ankle placement. These features are anatomically related to visible heel elevation, but a 2D still cannot establish floor contact across perspective, shoe shape, crop, or occlusion. The binary task excludes the third folder rather than establishing that its images are negative for heel lift. The 53 original-test and 144 stricter-group Good→Bad predictions are material false-positive evidence against treating this folder classifier as a calibrated coaching detector.

## Video-model comparison

There is **no QEVD heel video classifier** in this workspace. The existing QEVD Tasks Lite model targets **clip-level shallow depth feedback**: its selected official test subset has 52 clips, positive precision 0.632, recall 0.800, F1 0.706 (`[[30,7],[3,12]]`), and worker IDs are not verified performer IDs. The later expanded QEVD depth experiment reports F1 0.645 on the previously inspected 52-clip subset as a benchmark, not a fresh test. Neither result can be compared numerically with Zenodo heel image F1.

The relevant existing **video heel** contrast is REHAB26 Tasks Full: five participant-held-out folds on 121 selected annotated repetition observations (101 instructed-correct, 20 instructed-heel-error) gave positive-class precision 0.864, recall 0.950, F1 0.905. It uses 64-sample temporal pose summaries and staged source labels. Zenodo uses independent stills, Lite pose, `Good` versus `Bad Heel` folders, and unverified participant grouping. Similar F1 values therefore do not mean equivalent real-world heel-lift accuracy.

## Reproduce and next evidence

From the repository root, with the existing ignored cache and source ZIP:

```powershell
.\.venv\Scripts\python.exe -m static_squats.group_audit > reports\phase8b3\group_audit.json
.\.venv\Scripts\python.exe -m static_squats.group_audit --evaluate > reports\phase8b3\strict_group_audit.json
.\.venv\Scripts\python.exe -m static_squats.group_audit --background-sheet reports\phase8b3\background_overlap_sheet.jpg
.\.venv\Scripts\python.exe -m pytest tests\test_static_squats.py tests\test_zenodo_squat.py -q -p no:cacheprovider --basetemp data\processed\zenodo_static\pytest_audit
```

The JSON files and contact sheet remain under ignored `reports/`; do not distribute source imagery. The next defensible test requires verified participant/recording IDs and independently reviewed per-attempt labels that separate **normal torso inclination** from a defined back fault and show **visible heel-floor contact**. Hold people and recordings out, mark unassessable views, and keep future webcam test recordings untouched during training and threshold choice. Existing high source-folder scores alone do not justify retraining, replacing, or promoting either model.
