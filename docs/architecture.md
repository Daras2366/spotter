# Spotter repository architecture

Run Python commands from the repository root. The browser sends original camera JPEGs over the local WebSocket to `backend.app`; `backend.runtime` runs `spotter_ml.core.pose_detector.PoseDetector` and `spotter_ml.exercises.squat.live.LiveSquats` in a separate session per connection. The root `webcam.py` uses those same runtime classes for OpenCV preview, squat counting, and standing curl counting. The root `squat_replay.py` remains the small, stable synthetic counting entry point.

| Area | Responsibility |
| --- | --- |
| `spotter_ml/core/` | Shared pose detection, camera-view classification, capture timing, and geometry |
| `spotter_ml/exercises/squat/` | Squat segmentation, live state, frozen Tasks Full heel assessment, and experimental ALEX/Zenodo inference |
| `spotter_ml/exercises/curl/` | Standing curl features and independent arm repetition tracking |
| `backend/` | FastAPI transport and headless session runtime; no duplicated feature or tracker implementation |
| `research/curl/` | Offline curl datasets, exploratory models, inference, and domain-shift evaluation |
| `offline/`, `training/`, `form/`, `squat_errors/`, `static_squats/`, `dataset_audit/`, `annotations/` | Existing separately versioned data, training, evaluation, and annotation pipelines |
| `scripts/` | Runnable setup, diagnostics, validation, and recorded replay commands |
| `frontend/` | npm-managed React application; dashboard and history use labeled demo data |
| `docs/` | Research overview, curl research, and the [migration map](migration.md) |

The runtime resolves the repository root through `spotter_ml.paths`. Existing model bundles, datasets, and reports remain under `models/`, `data/`, and `reports/`. Artifact hash checks, feature schemas, model thresholds, inference timing, and tracker rules remain in the original implementations. The browser submits distinct frames at up to 15 FPS and therefore does not run the frozen Tasks Full classifier's genuine 30 FPS raw-capture path. The standalone webcam can still use that path when its original capture requirements are met.

## Entrypoints

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
.\.venv\Scripts\python.exe webcam.py --exercise squat --view side --camera 0 --experimental-form
.\.venv\Scripts\python.exe -m squat_replay --synthetic
.\.venv\Scripts\python.exe -m scripts.setup.download_model
```

From `frontend/`, run `npm ci`, `npm run dev`, `npm run test`, `npx tsc --noEmit`, `npm run build`, and `npm run lint`. The local browser URL is `http://127.0.0.1:5173/live-session`.
