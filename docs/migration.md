# Python module and documentation migration

Run the new `python -m` commands from the repository root. The supported root commands `python webcam.py` and `python -m squat_replay` remain in place. Less frequently used root scripts moved without compatibility wrappers.

| Previous module or file | New module or file |
| --- | --- |
| `pose_detector` | `spotter_ml.core.pose_detector` |
| `camera_view` | `spotter_ml.core.camera_view` |
| `capture_stream` | `spotter_ml.core.capture_stream` |
| `geometry` | `spotter_ml.core.geometry` |
| `squat_tracker` | `spotter_ml.exercises.squat.tracker` |
| `live_squats` | `spotter_ml.exercises.squat.live` |
| `experimental_squat` | `spotter_ml.exercises.squat.experimental` |
| `squat_research` | `spotter_ml.exercises.squat.tasks_full` |
| `curl_features` | `spotter_ml.exercises.curl.features` |
| `repetition_tracker` | `spotter_ml.exercises.curl.tracker` |
| `curl_binary_pilot` | `research.curl.binary_pilot` |
| `curl_domain_shift` | `research.curl.domain_shift` |
| `curl_labels` | `research.curl.labels` |
| `curl_named_features` | `research.curl.named_features` |
| `curl_named_infer` | `research.curl.named_infer` |
| `curl_named_train` | `research.curl.named_train` |
| `curl_offline` | `research.curl.offline` |
| `diagnose_camera_view.py` | `python -m scripts.diagnostics.camera_view` |
| `diagnose_zenodo_modes.py` | `python -m scripts.diagnostics.zenodo_modes` |
| `probe_squat_pipeline.py` | `python -m scripts.diagnostics.squat_pipeline` |
| `download_model.py` | `python -m scripts.setup.download_model` |
| `replay_experimental_squat.py` | `python -m scripts.replay.experimental_squat` |
| `validate_capture_replay.py` | `python -m scripts.replay.capture` |
| `validate_live_squat_replay.py` | `python -m scripts.replay.live_squat` |
| `validate_auto_inference.py` | `python -m scripts.validation.auto_inference` |
| `validate_rehab26_boundaries.py` | `python -m scripts.validation.rehab26_boundaries` |
| `validate_research_live.py` | `python -m scripts.validation.research_live` |
| `validate_squat_recordings.py` | `python -m scripts.validation.squat_recordings` |
| `CURL_RESEARCH.md` | `docs/curl/research.md` |
| `CURL_REVIEW_GUIDE.md` | `docs/curl/review_guide.md` |

`backend.replay_check` remains beside the backend because it compares that backend's session runtime with the standalone path. The existing package names under `offline/`, `training/`, `form/`, `squat_errors/`, `static_squats/`, `dataset_audit/`, and `annotations/` remain unchanged. Their saved model and report paths are unchanged.
