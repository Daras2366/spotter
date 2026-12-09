# Offline squat source-class research

The original Phase 8B.1 six-class benchmark below remains historical. Later work includes [temporal experiments and a local video tester](phase8b4.md), [Tasks Full REHAB26 contrasts](phase8b6.md), and [separate ALEX source-criterion baselines](phase8b8.md). These results have different labels and evaluation units.

This package trains and evaluates **research-only classifiers for the original REHAB26 squat instruction classes**. It does not assess independently reviewed simultaneous mistakes, produce corrective feedback, count repetitions, or run in the webcam. The source [REHAB26-ViewAngles v1 record](https://zenodo.org/records/23018128) is CC BY-NC 4.0 for academic/non-profit, noncommercial research. Keep source arrays, per-participant predictions, fold models and generated reports local.

## Input and task

Phase 8A.3's ignored `data/processed/rehab26_squats/` directory must already contain `index.csv`, `manifest.json` and `lopo_folds.json`. `squat_errors.data.load_dataset()` checks the source annotation SHA-256, exactly **1,662 camera observations from 554 physical repetitions and five people**, one original source label and interval across each rep's three views, all 96 feature names in order, finite-or-missing numeric values, and every outer fold's participant and rep separation. The **X** matrix has shape `(1662,96)`; **y** is the original six-class code in the manifest order. Source IDs, filenames, recording order, camera and nominal viewing angle stay metadata, not model inputs. A complete, source-annotated repetition supplies each input row; segmentation is assumed, not evaluated.

The six targets are `CORRECT`, `ERR_SHALLOW_SQUAT`, `ERR_LIFTED_HEELS`, `ERR_TORSO_TO_SIDE`, `ERR_KNEES_INSIDE`, and `ERR_KNEES_FORWARD`. They are exclusive *source instruction* categories. `ERR_KNEES_INSIDE` includes inward **ankle or knee** movement. `ERR_KNEES_FORWARD` is retained for source research but is **not** a generic fitness warning. No unmentioned code becomes an independently verified negative label. The source's provisional inclusive endpoint convention and one-clip aspect-ratio verification carry forward unchanged.

## Evaluation protocol

Five **outer leave-one-person-out** folds evaluate one person at a time. All their repetitions and three synchronized views stay outside training and inner selection. Within the other four people, grouped inner leave-one-person-out macro-F1 chooses among compact, fixed model settings. The chosen pipeline is refitted on all four and predicts the outer person once. Median imputation, optional missing indicators, StandardScaler, class weights and all tree fits are learned from training people only. Each physical rep has exactly three camera rows, so every physical rep contributes equally to the pooled observation score; views do **not** provide independent people or a confidence interval.

Primary families: most-frequent and seeded stratified DummyClassifier; regularized multiclass Logistic Regression; Random Forest; Extra Trees; scaled RBF SVM with decision scores rather than ungrouped probability calibration; and CPU XGBoost with a multiclass probability objective. The pinned [XGBoost 3.4.1 release](https://pypi.org/project/xgboost/) has a Python 3.12 Windows x64 wheel. XGBoost uses training-only balanced sample weights for its weighted candidate. The exact candidate grid and seed are saved in ignored `reports/phase8b1/training_config.json`.

The dummy models reveal what can be achieved without movement features. Logistic Regression learns six sets of feature weights and converts their scores into class probabilities; regularization limits extreme coefficients. A decision tree repeatedly chooses splits that reduce class mixture (often measured with **Gini impurity**). Random Forest averages many bootstrap-trained trees; Extra Trees randomizes split choices further. XGBoost adds trees in sequence to reduce the current prediction loss. The RBF SVM learns a nonlinear class boundary after scaling. These methods can all memorize participant or camera quirks, which is why every learned setting is confined to development people. Class weighting changes the training penalty for common versus rare classes; it is not a substitute for more independent people.

**Macro F1** averages the six class F1 values equally. F1 balances precision (how many predicted class examples were right) and recall (how many source examples were found). **Balanced accuracy** averages class recalls. Weighted F1 weights each class by support and can therefore favor the common `CORRECT` class. Confusion matrices expose which instructions are confused. Mean outer-person macro F1 and pooled outer-prediction macro F1 are reported separately. With five people, their fold variation is descriptive uncertainty, not a dependable population interval. A model's class probability is its own uncalibrated confidence; log loss and summed multiclass Brier score penalize confident mistakes. SVM decision scores are not probabilities.

## Reproduce using the existing Python 3.12 `.venv`

Run in the repository root after permitted Phase 8A.3 preparation:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m squat_errors.experiment primary
.\.venv\Scripts\python.exe -m squat_errors.experiment views
.\.venv\Scripts\python.exe -m squat_errors.experiment ablations
.\.venv\Scripts\python.exe -m squat_errors.experiment boundary
.\.venv\Scripts\python.exe -m squat_errors.experiment report
.\.venv\Scripts\python.exe -m squat_errors.verify
.\.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider --basetemp=.test_tmp
.\.venv\Scripts\python.exe -m pip check
```

`primary` saves each fold's fitted pipeline and metadata under ignored `data/models/phase8b1/` and out-of-fold predictions and JSON metrics under ignored `reports/phase8b1/`. Every primary artifact includes feature order, class encoding, source annotation hash, train/test people, selected settings, versions and an artifact SHA-256 in `primary.json`. `views` refits predeclared Logistic and Forest candidates for nominal front/side bins with development-selected settings; the side bins have only about four examples per named class per person. `ablations` tests predefined feature families without selecting them from outer labels. `boundary` checks one-frame endpoint sensitivity using existing inclusive-trained models and does not overwrite the original prepared dataset. `report` generates local `README.md`, analysis JSON and plots. No command produces an application model.

The local report is [reports/phase8b1/README.md](../reports/phase8b1/README.md) after a run. Its exploratory leader by mean outer-person macro F1 was Logistic Regression (**0.420**, pooled **0.421**) in the initial run, but subject scores ranged **0.221–0.613** and the worst named class, lateral torso movement, had **0.157 F1**. This is not reliable generalization or coaching performance. Phase 8A.3 EDA had already inspected all five people's labels, so even the nested outer results are exploratory rather than a completely untouched test. A genuinely independent participant set and annotation review are needed before treating any of these source classes as robust real-world mistake detection.
