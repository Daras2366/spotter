# Phase 8B.7: ALEX-GYM-1 local acquisition gate

Verified on 2026-12-09. No ALEX model was trained.

## Local files and integrity

The user-downloaded `ALEX-GYM-1-20261208T131955Z-1-001.zip` is on the OneDrive Desktop (1,857,437,478 bytes). Its 14,386 ZIP members total 2,462,238,622 uncompressed bytes. Python `ZipFile.testzip()` found no CRC error; available disk space was about 173 GB. The archive has 7,181 JPEGs, 7,201 NPY arrays, two squat pose JSON files, and one `lunges.xlsx`. It has **no `squat.xlsx`**, README, license, original MP4, or participant metadata file. Its squat content includes 3,136 `Squat_Frames/*.jpg` files; both 22,032,603-byte frontal and 21,256,621-byte lateral pose JSON files are present.

An already extracted, Git-ignored folder at `data/raw/ALEX-GYM-1-20261208T131955Z-1-001/ALEX-GYM-1/` has the same squat JSON and frame paths **plus a 34,930-byte `squat.xlsx` absent from this ZIP**. Its origin and checksum against an official source are unverified. No further extraction or download was needed. `.gitignore` already excludes `data/` and `reports/`.

## Rights and labels

The [official repository](https://github.com/AhmedYasserrr/ALEX-GYM-1) links processed data and pretrained weights but supplies no dataset training or model-weight redistribution terms in its README or repository root. The [paper](https://www.scitepress.org/Papers/2025/136694/136694.pdf) is CC BY-NC-ND 4.0; that paper license does not establish rights for the dataset. The local archive contains no license. **Research training permission remains unverified.**

The local spreadsheet has 295 squat rows. Each row has frontal and lateral recording numbers and `NumIdx` 0–4. There are 59 distinct recording pairs (118 recording numbers), each with exactly five indexed squat samples. These are **295 annotated paired-view samples or nominal repetitions**, not 295 verified independent people or 295 independent recordings. The spreadsheet has no participant, session, frame interval, or timestamp column. The 45 people and 295 squat videos reported for the full study cannot be resolved into a squat-only participant count or independent participant groups from these files. Actual squat participant count and positive/negative participant counts are unknown.

The spreadsheet's original Boolean criteria assign `1` when satisfied and `0` when not satisfied. The table counts failure (`0`) as the potential positive, and satisfaction (`1`) as the source negative; these are **source criteria**, not validated Spotter mistake labels. No spreadsheet value is blank.

| Original criterion | Failure / potential positive | Satisfied / source negative | Unknown labels | Recording pairs with failure |
| --- | ---: | ---: | ---: | ---: |
| Whole Feet Flat On the Floor (lateral) | 56 | 239 | 0 | 14 |
| Hips are lower than knees level (lateral) | 244 | 51 | 0 | 53 |
| Lower back neural [sic] (lateral) | 20 | 275 | 0 | 4 |
| Feet Out 30 (frontal) | 143 | 152 | 0 | 32 |
| Bend Hips and Knees Simultaniously [sic] (lateral) | 50 | 245 | 0 | 10 |
| Hips backwards (lateral) | 114 | 181 | 0 | 23 |

The five lateral criteria and frontal criterion sum exactly to the provided row scores. Labels are at **indexed sample level**. Each index has 16 ordered pose entries for each view, but there are no per-frame labels. A physical repetition interpretation is plausible from the five indices per recording pair; original repetition boundaries and whether each index is a complete physical repetition are not documented in the files. The paired recording numbers and shared index support front/lateral pairing, but frame-level synchronization and capture timing cannot be verified.

## Feature and training decision

Both JSON files have shape `(295, 16, 33, 3)`: 33 MediaPipe-like landmarks with normalized image X/Y and relative Z, but **no visibility, presence, world coordinates, timestamps or image dimensions**. All-zero landmarks/frames occur (front: 6,039 landmarks / 183 frames; lateral: 23,166 / 702), so zero cannot be treated as an observed coordinate. The existing Tasks Full path expects its own timed, visibility-aware video extraction and repetition summaries. The 3,136 squat JPEGs are sampled frames rather than original videos; the 3,143 squat NPY files are 224×224 RGB arrays. Neither file set restores a full timed repetition or visibility scores. Feature compatibility with the existing model input is therefore unestablished. RGB reprocessing is deferred until rights and participant groups are resolved.

Depth is a **potential separate ALEX criterion** for lateral research: hips below knees is not equivalent to REHAB26's staged shallow squat class. Flat feet is broader than heel lift. Neutral lower back is not torso inclination and has only 20 failures in four recording pairs, with no proven spinal representation. Unknowns in other sources remain unknown; these labels were not merged with REHAB26 or Zenodo. No participant-grouped split, source-specific model result, cross-dataset transfer result, or combined model is defensible yet. Historical models and metrics remain unchanged.

**Next smallest task:** obtain written author confirmation for noncommercial training and model-weight use, the official `squat.xlsx` provenance, and a stable anonymized participant ID for every recording pair (plus whether each `NumIdx` is one full repetition). Then verify the squat-only independent-person and per-criterion person counts before preparing any features.

Draft clarification request (not sent):

> I downloaded the ALEX-GYM-1 processed-data ZIP for a noncommercial exercise-form research prototype. May I train models on its squat labels, poses and frames, and may I redistribute derived model weights with attribution? Please state the dataset license and any consent restrictions. My ZIP has the squat pose JSON and frames but no squat.xlsx or license; where is the official annotation file? Could you provide anonymized participant IDs for the 59 squat front/lateral recording pairs, clarify whether NumIdx 0–4 denotes complete physical repetitions, and describe front/lateral frame synchronization?
