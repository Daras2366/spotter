# Phase 6: preliminary supervised squat repetition detection

This experiment uses REHAB24-6 Camera17 only. It keeps the webcam and curl tracker unchanged. The [source record](https://zenodo.org/records/13305826) is CC BY-NC 4.0 and additionally describes academic/nonprofit noncommercial research use; check rights before product use or redistribution. Raw videos, processed arrays, reports and the fitted model stay under Git-ignored `data/` and `reports/`.

## Run from PowerShell

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m dataset_audit.download_metadata
.\.venv\Scripts\python.exe download_model.py
.\.venv\Scripts\python.exe -m offline.acquire_squats
.\.venv\Scripts\python.exe -m offline.acquire_squats --download
.\.venv\Scripts\python.exe -m offline.process_all_squats
.\.venv\Scripts\python.exe -m training.experiment
.\.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider --basetemp=.test_tmp
```

The acquisition command first prints the exact Camera17 file sizes and already-present files. `--download` fetches only missing individual ZIP members via HTTP byte ranges and checks each ZIP CRC. `process_all_squats` reuses an existing extraction only when its version, source/model hashes and alignment match. It writes `reports/phase6/camera17_audit.json`. `training.experiment` writes the split, chosen configuration, test scores, two test plots and `data/models/phase6/squat_rf.joblib`. The model artifact is for local research, not deployment.

## What X and y mean

Each video's Phase 5 raw feature matrix is `(frames,12)`. At frame `t`, a **causal sliding window** contains only frames up to `t`; it never sees future frames. For each of 12 raw measurements, the training code computes current value, mean, standard deviation, minimum, maximum, first-to-last change, valid fraction and current validity. Thus `X` has **96 columns** per frame. Windows reset at video boundaries. Missing values remain explicit in the raw arrays and are represented in `X` through validity columns. A median imputer fills missing numerical statistics after being **fit on training participants only** within each fold. It never treats unknown source labels as negative.

`y=1` on the source `last_frame` and two preceding frames of each annotated repetition; `y=0` on earlier frames **inside that repetition interval**. Three terminal frames are a declared training target width, not three independent repetitions. Frames outside source-annotated intervals are excluded from supervised training, because their activity is unknown. The binary correctness label is preserved in Phase 5 outputs but not used here. The same physical repetition seen by two cameras is one event; Camera18 is excluded from this initial training comparison.

## Trees, imbalance and grouped validation

A decision tree asks feature questions such as whether recent knee-angle change is below a value. At each split it seeks lower **Gini impurity**, `1 - sum(class_probability²)`. A Random Forest averages many trees built from randomized training samples and feature choices, reducing the instability of one tree. Completion frames are sparse relative to other annotated frames, so the forest uses `class_weight="balanced_subsample"`, which gives the rare event class more influence. This does not manufacture extra labels.

The deterministic seed-42 split reserves participants **2 and 5** as untouched test subjects; the other seven are development subjects. Phase 5 pilot participants 4 and 9 were already inspected, so they were excluded from the test draw. Every view of a person stays in one group, and only Camera17 is used. **Leave-one-participant-out** validation on the seven development subjects selects the window/model candidate and event decoder. Every validation fold fits its imputer and forest on the other six development people. The final imputer and forest are fitted on all seven development participants, then scored once on the two held-out participants. This grouped cross-validation avoids leakage from putting the same person's frames or views in both training and validation. The small number of people still makes the result uncertain; this is an initial benchmark, not a reliable deployment claim.

The squat-specific **rule benchmark** uses a causal knee-angle drop followed by a rise. It has separate movement-detection settings tuned on the development participants and makes no form-correctness judgment. It does not reuse or change the curl tracker.

## Decoding and metrics

The Random Forest predicts a probability per frame. A causal **event decoder** emits one completion when probability first crosses a development-selected threshold and applies a development-selected minimum separation. This prevents one long high-probability run from producing many counts. A source endpoint and predicted event match if they are within **15 frames (0.5 s at 30 FPS)**. Matching is one-to-one: a duplicate prediction cannot claim the same source rep twice. Precision is `TP/(TP+FP)`, recall is `TP/(TP+FN)`, and F1 is their harmonic mean. Count MAE is the mean absolute difference between scored predicted events and source rep counts per video. Exact-count accuracy is the fraction of videos with equal counts. Matched event latency is prediction frame minus source `last_frame`; negative means early.

Only events inside an annotated interval or up to 15 frames after its endpoint are **scored**. Predictions elsewhere are reported as unscored because the footage lacks verified activity labels. Therefore the reported count MAE and exact-count accuracy are **annotation-region conditional**, not whole-video counting claims. False events per idle minute are unavailable until idle footage is independently verified. The test plots show knee angles, source repetition boundaries, forest probabilities and both models' decoded events; shaded intervals are the known source regions.

## Limits and next review

The annotation convention is inferred as inclusive from adjacent source intervals; one-frame timing uncertainty remains. Camera17 includes front and half-profile views and 2D angles are view-dependent. The dataset has only nine squat participants, one Camera17 recording each. Report per-person scores and avoid generalization claims from two held-out people. Review the model against the rule benchmark and inspect errors before considering a GRU or TCN. No form-error classifier or deep sequence model is built here.

## Observed run (2026-12-02)

The seven newly acquired Camera17 files totaled **186,561,778 compressed bytes**, checked against ZIP CRCs. All nine Camera17 recordings yielded **30,028 decoded frames, 195 unique source repetitions, 100% pose detection and zero missing annotated frames**. Detection does not prove landmark accuracy. Across frames, left knee-angle validity was **97.10%**, right knee-angle validity **99.85%**, and torso-inclination validity **100%**. Per-video rates for all 12 features are in `reports/phase6/camera17_audit.json`. The extra Camera18 view of PM_038 was retained for QC but excluded from training and counting totals.

The seven development subjects supplied **15,681 known annotated frames**: 459 positive terminal frames and 15,222 earlier negative frames. Another 8,126 unannotated development frames were excluded from supervision. The two test subjects supplied 3,692 known frames (126 positive, 3,566 negative), with 2,529 unannotated frames excluded. These are frame labels, not unique-repetition counts. The selected forest used a 45-frame window (1.5 s), depth 8, minimum leaf size 10, 60 trees, `balanced_subsample`, probability threshold 0.45 and 30-frame event separation. The development-selected rule used a 20-degree movement drop, 90% recovery, EMA alpha 0.3 and 15-frame separation. These rule parameters detect movement cycles; they are **not** exercise correctness thresholds.

| Held-out, annotation-region conditional | Random Forest | Squat rule |
| --- | ---: | ---: |
| Event TP / FP / FN | 30 / 17 / 12 | 30 / 12 / 12 |
| Precision / recall / F1 | 0.638 / 0.714 / **0.674** | 0.714 / 0.714 / **0.714** |
| Count MAE / exact-count accuracy | 2.5 / 0 of 2 videos | 0.0 / 2 of 2 videos |
| Mean matched-event timing | 279 ms early | 290 ms early |
| Events outside scored regions | 1, unscored | 2, unscored |

The development leave-one-person-out F1 was **0.706** for the forest and **0.569** for the rule. On held-out participant 2 (`PM_022`, 22 source reps), forest F1 was 0.870 and rule F1 1.000. On participant 5 (`PM_043`, 20 source reps), forest F1 was 0.465 and rule F1 0.400. The rule predicted exactly 20 scored events for participant 5 but matched only eight; its perfect count there hides 12 missed and 12 extra events. Review the two `*_test_plot.png` files before changing any settings. These two held-out people do not support a credible population performance claim, and no full-video or idle false-event metric is available without verified negative footage.

## Phase 6C: development-only error analysis and causal GRU

The original Phase 6 benchmark, its model file and two-person held-out result are retained. Participants **2 and 5 are excluded from all Phase 6C training, early stopping, model/window selection and plotting**. They have already been evaluated in the project, so they are no longer a genuinely fresh final test. Use independent external people for that purpose. The seven development people (1, 3, 4, 6, 7, 8, 9) each form one outer leave-one-person-out fold. All views of one person would stay in one fold; this experiment loads Camera17 only.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m training.error_analysis
.\.venv\Scripts\python.exe -m training.phase6c
.\.venv\Scripts\python.exe -m training.decoder_sensitivity
.\.venv\Scripts\python.exe -m training.inference_benchmark
.\.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider --basetemp=.test_tmp
```

The new CPU-only PyTorch dependency is pinned in `requirements.txt`. `error_analysis.py` reproduces the original RF development folds, then writes source-duration/visibility summaries, per-person errors, a frame-level precision-recall curve and representative traces to ignored `reports/phase6c/`. `phase6c.py` compares the frozen rule and RF with a GRU on the **same outer participants and original source annotations**. Results, loss curves, event plots and per-person charts stay under ignored `reports/phase6c/`; fold checkpoints stay under ignored `data/models/phase6c/`. No form-error model or webcam integration is added.

### Data and model shapes

Each video starts as ordered `(frames, 12)` raw squat features and a matching `(frames, 12)` Boolean validity mask. A normalizer learns each feature's mean and standard deviation using **only annotated frames from the outer training participants**; unavailable values become normalized zero, accompanied by a zero mask. Thus each time step has **24 numbers**: 12 normalized values plus 12 validity indicators. A causal sequence at frame `t` contains only `t-W+1 ... t`, with zero padding at the start of a video. Training batches have shape `(batch, W, 24)`; tested windows are **45 frames (1.5 s)** and **120 frames (4 s)** at 30 FPS. No window crosses a video boundary or sees future frames. The GRU has one recurrent layer with 16 hidden values and a linear layer returning `(batch,)` completion **logits** for each window's final frame. A sigmoid converts logits to probabilities for inference.

`training_targets` supplies `y=1` for the source endpoint and two preceding frames, `y=0` for earlier **annotated** frames, and an exclusion mask outside annotated intervals. Training keeps every positive and every third known negative to limit CPU work; it computes `pos_weight = sampled_negatives / positives` from that training fold only. Validation and event scoring retain all available frames. This sampling is fixed in advance and makes raw frame accuracy especially misleading: nearly every annotated frame is negative. Use event precision, recall, F1, count error and timing after one-to-one matching instead.

An unknown frame can appear as **past input context** in a window whose final frame has a known annotation. It never supplies a supervised target or a training-only normalization statistic. This distinction allows causal history without pretending that unannotated activity is idle.

### Training and fair comparison

A PyTorch `Dataset` stores `(window, label)` pairs and a `DataLoader` shuffles training **batches**; an **epoch** is one pass over those samples. In each batch the GRU performs a **forward pass** to produce logits. `BCEWithLogitsLoss` combines sigmoid and binary cross-entropy stably; it penalizes the rare positive class more through training-only class weighting. **Backpropagation** computes gradients, and Adam uses those gradients plus adaptive running estimates to update weights at learning rate 0.001. A separate inner participant selects an epoch by validation loss with patience 2 (maximum 8 epochs). The model is then refit on all six outer-training people for that selected number of epochs and evaluated once on the seventh. This avoids using the outer participant for early stopping.

A basic RNN repeatedly updates a hidden state and may struggle to retain long context. A **GRU** uses learned gates to decide what history to keep or replace; it is smaller than an LSTM, which uses an additional cell state and gate. The Random Forest instead receives 96 rolling summary numbers for the current frame and does not retain the ordered sequence. The GRU's hidden state after `W` time steps is `(1, batch, 16)`; its final 16 numbers feed the linear output. All models receive the same source endpoint definition and ±15-frame primary event tolerance, although their input representations differ.

The GRU decoder uses a fixed 0.5 probability threshold and 30-frame refractory separation chosen **before** GRU training; threshold sensitivity may be examined on development data only. The causal decoder fires on a threshold crossing without waiting for future peaks. A missing feature stays masked; this dataset has no whole-frame pose failures, so behavior after a truly missing-pose interval is not empirically validated. Unannotated footage remains unscored, and no verified idle rate exists. Choosing between two GRU windows on the same seven development folds makes their reported comparison optimistic even without touching participants 2 and 5.

### Initial development-only error analysis

The reproduced Phase 6 RF validation exactly matches its saved score: **101 matched, 32 extra, 52 missed events; precision 0.759, recall 0.660, F1 0.706; count MAE 3.14** across 153 development repetitions. The rule has F1 0.569. Matched RF events average **229 ms early** relative to source endpoints. Per-person RF F1 ranges from **0.400 to 1.000**, so the aggregate hides substantial participant variation. The ignored `reports/phase6c/rf_failure_person_*.png` traces show the two lowest-F1 development people, and `rf_precision_recall.png` shows frame-level threshold tradeoffs on known annotated frames only.

Correct source repetitions have median duration **3.50 s** (103 reps) and incorrect ones **3.27 s** (50 reps). Mean knee-feature validity within reps is **99.6%** and **96.5%**, respectively; this is a descriptive association, not evidence that missingness caused errors. Every development rep lasts longer than the RF's 45-frame (1.5 s) window; **68.6%** exceed 90 frames and **1.3%** exceed 150 frames. Rolling means/minima/maxima therefore discard order within the window and cannot describe an entire slower rep, but the audit alone does not prove that this caused specific mistakes. At the source endpoint, median mean-knee-angle rise from the repetition minimum is **67°**; **13.7%** of reps show under 20° rise. Endpoint recovery is variable, so `last_frame` is a useful source target but not a universally identical physical pose. The three positive terminal frames and a crossing decoder can contribute to early events; the observed 229 ms mean is larger than the 67 ms target width alone. The plots and participant differences warrant inspection before attributing a single cause.
### Observed Phase 6C comparison (seven development people)

The GRU architecture uses one 16-unit layer and a single linear completion logit. Window candidates, 45 and 120 frames, were declared before training. Each outer fold trains on six people; an inner person chooses the epoch, then the GRU refits on all six before evaluation on the seventh. Fixed GRU decoding uses threshold 0.5 and 30-frame separation. The RF and rule retain their original development-selected settings. Primary event matching is one-to-one within **±15 frames**.

| Development metric, 153 source reps | RF | Squat rule | GRU 45 | GRU 120 |
| --- | ---: | ---: | ---: | ---: |
| Matched / extra / missed events | 101 / 32 / 52 | 80 / 48 / 73 | 73 / 63 / 80 | 73 / 65 / 80 |
| Precision / recall / F1 | .759 / .660 / **.706** | .625 / .523 / .569 | .537 / .477 / .505 | .529 / .477 / .502 |
| Count MAE / exact-count accuracy | 3.14 / 2 of 7 | 3.57 / 3 of 7 | 2.43 / 6 of 7 | 2.14 / 6 of 7 |
| Mean signed / absolute matched timing | −229 / 284 ms | −323 / 328 ms | −315 / 325 ms | −301 / 323 ms |
| Events outside scored regions | 3 | 1 | 21 | 22 |

The GRU's apparently better count MAE and exact-count rate do **not** mean better repetition detection: it misses 80 source events and produces 63–65 extra scored events. Among 11 source reps longer than 4.5 s, all three approaches matched just one; the longer GRU window did not solve this. The 45-frame GRU is the selected **GRU candidate** by the predefined development F1, but the **Random Forest remains the recommended counting benchmark** because its event F1, precision, recall, and timing are better and it is simpler. No new held-out evaluation was performed. The earlier two-person test cannot validate this choice because its results were already known.

This is a practical comparison, not an architecture-only causal experiment: the RF and rule settings were previously tuned on these development people, while the GRU primary decoder was fixed before training. Inputs also differ (RF rolling summaries versus GRU ordered values and masks). The RF recommendation is provisional and needs a fresh external participant test, with a preregistered selection protocol, before any generalization claim.

Training losses fell from about 1.21 to 0.73 on average; inner validation losses generally fell but rose slightly after the best epoch in six of seven folds, triggering early stopping or selection of an earlier epoch. This is evidence of some participant-specific overfitting after the early improvement, while the low outer-person event F1 also shows limited transfer across people. Training and validation losses use different class mixtures (sampled training negatives, all validation negatives), so their absolute levels should not be compared directly. `loss_w*_p*.png`, `gru_events_w*_p*.png`, `per_participant_f1.png`, and `gru_pr_w*.png` show these patterns locally. A low frame-level PR curve is expected with sparse terminal frames; frame accuracy would mostly reward predicting no event.

An exploratory **development-only** decoder grid checked thresholds 0.3–0.7 and separations 15, 30 and 45 frames for the 45-frame GRU. Its highest same-fold F1 was **0.600** at threshold 0.7 and 45-frame separation, still below the RF's 0.706, but this grid reuses the evaluation folds for selection and is **not** a new primary or unbiased score. It also left 35 predictions in unscored regions. The primary 0.5/30 result above remains unchanged. The chart `decoder_sensitivity.png` shows that decoder settings matter and that counts and event matching respond differently.

On one development recording (person 1, 5,191 frames), median CPU **offline batch pipeline** time was about **0.395 ms/frame** for RF rolling statistics plus imputation/prediction, **0.037 ms/frame** for GRU normalization/window construction/prediction, and **0.0049 ms/frame** for the rule. With windows/features already prepared, repeated **single-window model calls** took median **4.85 ms** for RF and **1.25 ms** for GRU. These are local CPU measurements (`reports/phase6c/cpu_timing.json`), exclude MediaPipe, and do not establish live end-to-end latency. Speed does not offset the GRU's lower event F1 in this pilot.
