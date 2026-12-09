# Phase 8B.8: ALEX recording-grouped pose baselines

Private, noncommercial exploratory research only. ALEX dataset license and the local `squat.xlsx` provenance remain **unverified**; no explicit training permission is claimed. The [official repository](https://github.com/AhmedYasserrr/ALEX-GYM-1) links the processed data but does not give data training terms. The author [notebook](https://github.com/AhmedYasserrr/ALEX-GYM-1/blob/main/code/notebook_test/algexgym_test.ipynb) assigns JSON poses to spreadsheet rows **positionally**. The JSON arrays contain no recording IDs, so exact pose identity cannot be checked independently. This run preserves source-specific targets and keeps data, predictions and weights Git-ignored.

## Data and method

The existing `squat.xlsx`, `front_pose_squat.json` and `lat_pose_squat.json` were reused under `data/raw/ALEX-GYM-1-20261208T131955Z-1-001/ALEX-GYM-1/`; no download or new extraction was needed. All 295 annotation rows have a unique front recording, lateral recording and sample index key. They form 59 paired recordings with indices 0–4, and each key has at least one matching front and lateral RGB frame filename. Both pose arrays contain exactly 295 sequences of shape 16×33×3, in the spreadsheet's row order. The original JPEGs are 1080×1920; normalized X was aspect-corrected for 2D geometry. MediaPipe's 33 landmark index convention is used, with hip/knee/ankle and heel/toe indices matching the existing Spotter geometry. Zero triplets and out-of-frame points are missing. The JSON supplies no visibility, world coordinates, frame rate or timestamps; none were invented.

Each sample becomes min/max/mean/range/observed-ratio summaries of relevant 16-frame lateral geometry. Features reuse Spotter's knee and hip angle calculation and existing fold-local imputation and classical model settings. Eligibility requires at least four observed frames of the relevant hip/knee or heel/toe geometry; 293/295 samples pass both tasks. Labels are source criteria: `0` means criterion failed (positive), `1` means satisfied (negative). They are not Spotter's rehabilitation-defined depth or exclusive heel-lift labels.

Five fixed StratifiedGroupKFold folds keep all five samples of each front/lateral recording pair together. The grouping key is the front recording number. Preprocessing and class weighting are fit on each training fold only. Final pipelines fit all 293 eligible rows for future **research only**. The folds are **recording-grouped, not participant-held-out**: one unidentified person could appear in several recordings. All metrics below pool out-of-fold predictions at the default classifier threshold; the classifier family was compared on these same folds, so choosing the best family from them is exploratory.

| Failed criterion, eligible labels | Model | Precision | Recall | Positive F1 | Balanced accuracy | Average precision | TN / FP / FN / TP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Hips below knees, 243 / 50 | Dummy | .829 | 1.000 | .907 | .500 | .816 | 0 / 50 / 0 / 243 |
| | Logistic Regression | .920 | .757 | .831 | **.719** | **.935** | 34 / 16 / 59 / 184 |
| | Random Forest | .886 | .930 | **.908** | .675 | .926 | 21 / 29 / 17 / 226 |
| | XGBoost | .895 | .844 | .869 | .682 | .914 | 26 / 24 / 38 / 205 |
| Flat feet, 56 / 237 | Dummy | .000 | .000 | .000 | .500 | .181 | 237 / 0 / 56 / 0 |
| | Logistic Regression | .322 | .518 | .397 | .630 | .329 | 176 / 61 / 27 / 29 |
| | Random Forest | **.541** | .357 | **.430** | **.643** | **.424** | 220 / 17 / 36 / 20 |
| | XGBoost | .364 | .429 | .393 | .626 | .378 | 195 / 42 / 32 / 24 |

The depth failure class occupies 243/293 eligible samples. Dummy's .907 positive F1 comes from predicting every sample positive; its balanced accuracy is .5 and its false-positive rate is 1.0. For flat feet, Random Forest fold positive F1 ranges from **0 to .762**, reflecting only 14 recording pairs with a source failure before pose filtering. The small recording groups, uncertain person overlap and positional annotation-to-pose mapping prevent an unseen-person performance claim. Full fold metrics, confusion matrices and per-row out-of-fold predictions are in `reports/phase8b8/`.

**Neutral lower back was not trained.** Its 20 source failures occur in only four recording pairs, and shoulder/hip landmarks do not measure lumbar neutrality. The other criteria were not added because the available view or sampled trajectory does not support a comparably clear assessment. ALEX hips-below-knees and flat-feet labels differ from REHAB26's staged shallow-squat and lifted-heels classes; the feature timing and missingness contracts also differ. Consequently no ALEX/REHAB26 transfer or combined model was fit. The existing Zenodo static Pose XGBoost artifact remains at `data/models/phase8b3/zenodo_three_class_xgboost.joblib` and was not retrained or applied to these 16-frame source targets.

Reproduce from the repository root:

```powershell
.\.venv\Scripts\python.exe -m squat_errors.alex_gym
```

Local outputs: `reports/phase8b8/{hips_below_knees,feet_flat}.json`, their four per-model `*_oof.csv` files, `lateral_features.npz`, and `data/models/phase8b8_alex/` with eight final pipelines and two feature-schema JSON files. The JSON reports contain source and artifact SHA-256 hashes. Historical models, Zenodo artifacts, webcam and curl tracker were unchanged.
