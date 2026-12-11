# Spotter

Spotter is a pose-based exercise research project with single-person webcam prototypes for standing curls and bodyweight squat counting. Squat mode can show experimental heel-lift research feedback when the original frozen model and capture requirements are met. Independent external validation is pending.

## Live frontend quick start

The Live Session route uses the existing local Python squat models. Dashboard and history still show clearly labeled demo data. From the repository root, install `requirements.txt` in Python 3.12 and ensure the existing Lite bundle and frozen ALEX/Zenodo artifacts are present. Start the backend in one PowerShell window:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

In a second PowerShell window:

```powershell
cd frontend
npm ci
npm run dev
```

Open `http://127.0.0.1:5173/live-session`, select **Start session**, and grant camera access. Vite uses port 5173 and stops if it is occupied. Use a clear side view with your whole body and feet in frame. The frontend requests a 30 FPS camera mode for preview and submits distinct frames to Lite inference at no more than 15 FPS. Browser feedback uses experimental ALEX depth and Zenodo back/heel pose models; it does not run the frozen Tasks Full heel classifier, whose original raw-capture contract requires genuine 30 FPS. The original webcam program remains available with `.\.venv\Scripts\python.exe webcam.py --exercise squat --view side --camera 0 --experimental-form`. For an alternate backend address, copy `frontend/.env.example` to `frontend/.env.local` and edit its URLs, then allow the frontend origin with `SPOTTER_ALLOWED_ORIGINS`. See [backend protocol](backend/README.md) for message shapes and limitations.

## Quick start (Windows PowerShell)

Use Python 3.12 from the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.setup.download_model
.\.venv\Scripts\python.exe webcam.py
```

The model download fetches Google's MediaPipe Pose Landmarker Lite into ignored `models/`. Press **Q** to close the webcam; **M**, **S**, **I** and **R** control preview orientation, displayed values, coordinate diagnostics and count reset. See [live curl details](#live-curl-prototype) for camera options and limitations.

## Live squat prototype

After installing the environment and downloading the public Lite bundle in the quick start, run:

```powershell
.\.venv\Scripts\python.exe webcam.py --exercise squat --view side --camera 0
.\.venv\Scripts\python.exe -m squat_replay --synthetic
```

For camera diagnostics, run `.\.venv\Scripts\python.exe webcam.py --exercise squat --view side --camera 0 --capture-diagnostics`. A raw-only five-second probe is `.\.venv\Scripts\python.exe webcam.py --exercise squat --view side --camera 0 --capture-probe-seconds 5`. The probe requests 30 FPS, prints the driver-reported mode, and measures delivered frame intervals without Lite pose processing or display. `--capture-width`, `--capture-height`, and `--capture-fourcc MJPG` can request alternate camera modes; check the *reported* mode because a driver may ignore a request.

Set a stable camera roughly perpendicular to your direction of movement. Keep your whole body, including both feet, in frame with even lighting. Start standing and return to standing between repetitions. Use `--camera 1` for another camera. Select the actual view explicitly. **R** resets counts and feedback, and **Q** exits. The mirror affects the preview only.

The counter uses visible hip, knee and ankle landmarks and timestamped knee-angle changes. One visible knee is sufficient for counting; the display states that form evidence is limited when only one is available. It shows movement phase, completed repetitions and partial attempts. The defaults in `squat_tracker.Settings` include a 12° start drop, 40° full excursion, 155° standing threshold, 80% recovery and 500 ms tracking timeout. A partial attempt now requires a more substantial or sustained knee bend so short stance changes do not increment it. These are tunable segmentation heuristics. Extended failures or overlong attempts clear the current cycle and preserve completed counts. The historical Random Forest event model requires the original feature, sampling, window and artifact contracts and is outside the live counting path.

**Optional heel-lift research feedback.** Place the original trusted, locally frozen files at `data/models/phase8b6_tasks_full_v1/frozen_heel_lift.json` and `data/models/phase8b6_tasks_full_v1/frozen_heel_lift.joblib`. Keep them local under the source terms. The original manifest must match the model SHA-256, version, feature order, feature width, preprocessing, and threshold, and must specify the original side-view Tasks Full contract. Supply Google's official Pose Landmarker Full float16 v1 at `models/pose_landmarker_full.task`. Its SHA-256 must be `4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad`. See the [frozen model guide](squat_errors/phase8b6.md).

A completed side-view rep can produce an experimental source-criterion detection or non-detection with an uncalibrated score, or an explicit abstention. A dedicated camera thread captures every delivered raw frame into a bounded in-memory buffer while Lite processes only the newest frame. The research path uses every unique real capture in the repetition, checks measured FPS within 0.5 of 30 and each inter-frame interval between 10 and 50 ms, then reprocesses with a fresh Full CPU VIDEO estimator. It uses measured FPS for feature resampling, as the offline contract does. The completion frame is included. Lower camera rates, gaps, occlusion, or an interval longer than the 768 MiB raw-frame buffer produce abstentions. At 1080 by 1920, that cap holds about 129 frames. Full inference uses one background worker; a rep completed while that worker is busy receives an abstention. No frames are saved or uploaded. Counting works with Lite alone. Recorded-input validation showed 1.9–2.4 seconds for post-rep Full inference on 64–79 frame repetitions, above the proposed 500 ms target. Physical webcam feedback remains to be checked by the owner. The optional `--experimental-form` mode also runs frozen ALEX depth and Zenodo back/heel pose models on the Lite stream; the browser route uses this mode.

Replay accepts a local JSON array of strictly increasing observations with `timestamp_ms`, `left`, and `right`. Knee angles are in degrees and missing angles use `null`.

```powershell
.\.venv\Scripts\python.exe -m squat_replay --observations "C:\path\to\squat_observations.json"
```

The synthetic smoke test exercises the same tracker as the webcam. For a fully annotated recording, add `--expected-ends "C:\path\to\endpoints.json"` with a JSON array of independently marked repetition end timestamps in milliseconds. Replay reports matched, missed and extra events, precision, recall, F1 and per-clip count absolute error using a 500 ms match tolerance by default. For a manual check, try slow and fast full squats, a paused squat, a shallow attempt, a brief occlusion and a longer tracking loss. Check that standing and small movements do not increment the count, the previous count survives loss, and reset clears the displayed rep and feedback. Then check side-view research feedback with the original files and confirm an unsupported view or missing artifact produces an abstention.

## Repository layout

| Path | Purpose |
| --- | --- |
| `frontend/` | TanStack Start app with a live squat route and demo dashboard/history |
| `backend/` | Local FastAPI WebSocket adapter over the existing squat pipeline |
| `webcam.py`, `squat_replay.py` | Stable manual webcam and synthetic replay entry points |
| `spotter_ml/` | Shared pose and geometry utilities plus squat and curl runtime logic |
| `research/curl/` | Exploratory curl models and offline data analysis |
| `scripts/` | Setup, diagnostics, recorded replay, and validation commands |
| `docs/` | Architecture, migration guide, and historical research documentation |
| `offline/` | REHAB24-6 video acquisition, preprocessing and squat event data |
| `training/` | Historical squat counting and event detection experiments |
| `form/` | Phase 7 source-correct/incorrect squat classification |
| `dataset_audit/` | Dataset inventory, acquisition checks and REHAB26 preparation |
| `squat_errors/` | REHAB26 and ALEX source-criterion training, evaluation and offline video testing |
| `static_squats/` | Separate Zenodo static-image experiments |
| `annotations/` | Proposed annotation contract and **synthetic** examples |
| `research/curl/offline.py`, `research/curl/labels.py`, [curl guide](docs/curl/research.md) | Offline curl features, conservative label handling and source audit |
| `tests/` | Automated tests |
| `data/`, `reports/`, `models/*.task` | Local datasets, derived results, weights and downloaded model files; Git-ignored |

Acquisition, preprocessing, training, evaluation and offline inference remain separate commands. Historical model results remain in their phase reports; the current Tasks Full research contrasts and the ALEX baselines are distinct models with different targets.


## Research and validation

The active squat application is separate from the exploratory curl classifiers and historical offline models. See [research results and curl prototype](docs/research_overview.md), [curl research](docs/curl/research.md), [architecture](docs/architecture.md), and [module migration](docs/migration.md).

Run the complete Python suite with `.\.venv\Scripts\python.exe -m pytest`, the synthetic replay with `.\.venv\Scripts\python.exe -m squat_replay --synthetic`, and frontend checks from `frontend/` with `npm run test`, `npx tsc --noEmit`, `npm run build`, and `npm run lint`.
