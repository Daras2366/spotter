# Local squat inference service

Run from the repository root after installing `requirements.txt` and placing the existing frozen artifacts and Lite pose bundle at their documented paths:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

The service only binds to the local interface in this command. `GET /api/health` reports availability and active sessions. `GET /api/capabilities` lists required files and the three experimental detectors. Artifact hashes and feature contracts are checked when each session starts; a missing or altered model returns a `model_unavailable` WebSocket error.

## WebSocket protocol

Connect to `ws://127.0.0.1:8000/ws/squat` from an allowed local origin. Each connection owns independent Lite pose, tracker, ALEX depth and Zenodo back/heel model state. At most two sessions are accepted. Messages are sequential:

1. Send text `{"type":"start"}`. Receive `{"type":"ready","session_id":"...","models_ready":{...},"model_initialization_ms":...}`.
2. For each **new camera frame**, send text `{"type":"frame","frame_id":"1","timestamp_ms":1234}` followed by its binary JPEG. Wait for the `result` before sending another frame. The browser client targets 15 FPS, sends at most one frame at a time, and uses `requestVideoFrameCallback` to avoid duplicate camera frames. Timestamps are monotonic milliseconds from the frame's video presentation time. Up to 2 MiB and 1920×1080 are accepted.
3. Receive `result` with pose landmarks, tracking/view/phase, count/partials, latest completed rep, independent detector state/label/reason/score, processing time and original `frame_id`. `prediction` means a source-specific model produced a result; `waiting`, `observing`, `unsupported_view` and `unavailable` are abstentions.
4. Send `{"type":"reset"}` to clear count and model state while retaining VIDEO timestamp monotonicity. Receive `reset` before sending another frame.
5. Send `{"type":"end"}` or close the socket. The server releases its model and worker. Connection errors do not reset completed counts in a still-open session.

Malformed JSON, invalid JPEG, nonmonotonic timestamps and inference failures return structured `error` messages. Frames are kept in memory for inference only; this service does not save or upload them. The browser protocol does not supply the genuine original 30 FPS raw stream required by the separate frozen Tasks Full heel classifier. It uses the existing Zenodo pose-based heel detector and preserves the Full model's validation gate. The source models are experimental and their scores are uncalibrated for webcam use.

Replay parity against the standalone processing path:

```powershell
.\.venv\Scripts\python.exe -m backend.replay_check data/raw/rehab26_viewangles/rgb_sample/ex6_Vasil_cam3.mp4 --max-frames 180 --stride 2
```
