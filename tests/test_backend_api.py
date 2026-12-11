"""The browser wire contract must keep sessions isolated and reject bad frames."""

import cv2
import numpy as np
import pytest
from pathlib import Path
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend import app as backend_app


class FakeRuntime:
    instances = []

    def __init__(self):
        self.session_id = f"test-{len(self.instances) + 1}"
        self.count = 0
        self.closed = False
        self.last_timestamp = -1
        self.instances.append(self)

    def process(self, frame, frame_id, timestamp_ms):
        assert frame.shape == (240, 320, 3)
        if timestamp_ms <= self.last_timestamp:
            raise ValueError("Frame timestamps must increase strictly")
        self.last_timestamp = timestamp_ms
        self.count += 1
        blank = {"state": "waiting", "label": None, "reason": None, "score": None,
                 "score_description": None, "source": "source", "model": "model",
                 "observation_unit": "movement_window", "rep_id": None, "window_id": None}
        return {"type": "result", "session_id": self.session_id, "frame_id": frame_id,
                "timestamp_ms": timestamp_ms, "processing_ms": 1.0,
                "frame_width": 320, "frame_height": 240, "pose_detected": False,
                "tracking_status": "No pose detected", "view_status": "NO_POSE",
                "position_hint": "Move into view", "landmarks": [],
                "repetitions": self.count, "partial_attempts": 0, "phase": "STANDING",
                "detectors": dict.fromkeys(("depth", "back", "heel"), blank),
                "completed_rep": None, "latest_completed_rep": None}

    def reset(self):
        self.count = 0
        return {"type": "reset", "session_id": self.session_id,
                "repetitions": 0, "partial_attempts": 0, "phase": "STANDING"}

    def close(self):
        self.closed = True


def test_health_and_capabilities():
    with TestClient(backend_app.app) as client:
        assert client.get("/api/health").json()["service"] == "local_squat_inference"
        data = client.get("/api/capabilities").json()
        assert data["exercise"] == "bodyweight_squat"
        assert set(data["detectors"]) == {"depth", "back", "heel"}


def test_wire_protocol_reset_and_cleanup(monkeypatch):
    FakeRuntime.instances.clear()
    monkeypatch.setattr(backend_app, "SquatSessionRuntime", FakeRuntime)
    jpeg = cv2.imencode(".jpg", np.zeros((240, 320, 3), dtype=np.uint8))[1].tobytes()
    with TestClient(backend_app.app) as client:
        with client.websocket_connect("/ws/squat") as ws:
            ws.send_json({"type": "start"})
            assert ws.receive_json()["type"] == "ready"
            ws.send_json({"type": "frame", "frame_id": "1", "timestamp_ms": 100})
            ws.send_bytes(jpeg)
            result = ws.receive_json()
            assert result["frame_id"] == "1" and result["repetitions"] == 1
            ws.send_json({"type": "frame", "frame_id": "2", "timestamp_ms": 100})
            ws.send_bytes(jpeg)
            assert ws.receive_json()["code"] == "invalid_frame"
            ws.send_json({"type": "reset"})
            assert ws.receive_json()["repetitions"] == 0
            ws.send_json({"type": "frame", "frame_id": "3", "timestamp_ms": 101})
            ws.send_bytes(b"not jpeg")
            assert ws.receive_json()["code"] == "invalid_frame"
            ws.send_json({"type": "end"})
            assert ws.receive_json()["type"] == "ended"
    assert FakeRuntime.instances[0].closed
    assert backend_app.app.state.active_sessions == 0


def test_independent_sessions_and_origin(monkeypatch):
    FakeRuntime.instances.clear()
    monkeypatch.setattr(backend_app, "SquatSessionRuntime", FakeRuntime)
    with TestClient(backend_app.app) as client:
        with client.websocket_connect("/ws/squat", headers={"origin": "http://127.0.0.1:5173"}) as first:
            first.send_json({"type": "start"})
            first_id = first.receive_json()["session_id"]
            with client.websocket_connect("/ws/squat", headers={"origin": "http://localhost:5173"}) as second:
                second.send_json({"type": "start"})
                second_id = second.receive_json()["session_id"]
                assert first_id != second_id
                assert client.get("/api/health").json()["active_sessions"] == 2
                second.send_json({"type": "end"})
                assert second.receive_json()["type"] == "ended"
            first.send_json({"type": "end"})
            assert first.receive_json()["type"] == "ended"
    assert all(instance.closed for instance in FakeRuntime.instances)
    assert backend_app.app.state.active_sessions == 0


def test_websocket_rejects_unlisted_origin():
    with TestClient(backend_app.app) as client:
        with pytest.raises(WebSocketDisconnect) as rejected:
            with client.websocket_connect("/ws/squat", headers={"origin": "http://untrusted.example:5173"}):
                pass
    assert rejected.value.code == 1008


def test_real_recorded_jpeg_round_trip():
    video = Path(__file__).resolve().parents[1] / "data/raw/rehab26_viewangles/rgb_sample/ex6_Vasil_cam3.mp4"
    if not video.is_file():
        pytest.skip("Optional local recorded input is unavailable")
    capture = cv2.VideoCapture(str(video))
    try:
        ok, frame = capture.read()
        assert ok
        frame = cv2.resize(frame, (270, 480))
        jpeg = cv2.imencode(".jpg", frame)[1].tobytes()
    finally:
        capture.release()
    with TestClient(backend_app.app) as client:
        with client.websocket_connect("/ws/squat") as ws:
            ws.send_json({"type": "start"})
            ready = ws.receive_json()
            assert all(ready["models_ready"].values())
            ws.send_json({"type": "frame", "frame_id": "recorded-0", "timestamp_ms": 0})
            ws.send_bytes(jpeg)
            result = ws.receive_json()
            assert result["type"] == "result", result
            assert result["frame_id"] == "recorded-0"
            assert result["frame_width"] == 270
            assert set(result["detectors"]) == {"depth", "back", "heel"}
            ws.send_json({"type": "end"})
            assert ws.receive_json()["type"] == "ended"
