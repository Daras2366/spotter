"""Local-only FastAPI transport for one-frame-at-a-time squat inference."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
import time
from pathlib import Path

import cv2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError
import numpy as np

from backend.runtime import SquatSessionRuntime
from backend.schemas import FrameHeader, InferenceResult
from webcam import MODEL_PATH

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORIGINS = ("http://127.0.0.1:5173", "http://localhost:5173",
                   "http://127.0.0.1:4173", "http://localhost:4173",
                   "http://127.0.0.1:3000", "http://localhost:3000")
ALLOWED_ORIGINS = tuple(x.strip() for x in os.getenv("SPOTTER_ALLOWED_ORIGINS", ",".join(DEFAULT_ORIGINS)).split(",") if x.strip())
MAX_JPEG_BYTES = 2 * 1024 * 1024
MAX_SESSIONS = 2

app = FastAPI(title="Spotter Local Squat Inference")
app.add_middleware(CORSMiddleware, allow_origins=list(ALLOWED_ORIGINS), allow_methods=["GET"], allow_headers=["*"])
app.state.active_sessions = 0
app.state.session_lock = asyncio.Lock()


def artifact_status() -> dict:
    files = {
        "pose_lite": MODEL_PATH,
        "alex_depth": ROOT / "data/models/phase8b8_alex/hips_below_knees_logistic.joblib",
        "alex_schema": ROOT / "data/models/phase8b8_alex/hips_below_knees_schema.json",
        "alex_report": ROOT / "reports/phase8b8/hips_below_knees.json",
        "alex_fast_depth": ROOT / "data/models/alex_fast_depth/depth_logistic.joblib",
        "alex_fast_manifest": ROOT / "reports/alex_fast_depth.json",
        "zenodo_back": ROOT / "data/models/phase8b3/zenodo_bad_back_vs_good_xgboost.joblib",
        "zenodo_heel": ROOT / "data/models/phase8b3/zenodo_bad_heel_vs_good_xgboost.joblib",
        "zenodo_back_report": ROOT / "reports/phase8b3/pose_bad_back_vs_good.json",
        "zenodo_heel_report": ROOT / "reports/phase8b3/pose_bad_heel_vs_good.json",
    }
    return {name: path.is_file() and path.stat().st_size > 0 for name, path in files.items()}


@app.get("/api/health")
def health():
    return {"status": "available", "service": "local_squat_inference",
            "active_sessions": app.state.active_sessions,
            "model_validation": "performed when a session starts"}


@app.get("/api/capabilities")
def capabilities():
    present = artifact_status()
    return {"exercise": "bodyweight_squat", "supported_view": "side (either orientation)",
            "detectors": {"depth": "ALEX original after completed rep; ALEX fast for 8-15 poses",
                          "back": "Zenodo moving-pose window", "heel": "Zenodo moving-pose window"},
            "artifact_files_present": present, "can_initialize": all(present.values()),
            "model_validation": "artifact hashes and feature contracts checked on session start",
            "limitations": ["Experimental source-specific feedback, not webcam-calibrated accuracy",
                            "Browser frames do not supply the frozen Full model's 30 FPS raw-capture contract",
                            "Unsupported or ambiguous views and missing landmarks abstain independently"]}


def decode_and_process(runtime: SquatSessionRuntime, payload: bytes, header: FrameHeader) -> dict:
    if not 100 <= len(payload) <= MAX_JPEG_BYTES or payload[:2] != b"\xff\xd8" or payload[-2:] != b"\xff\xd9":
        raise ValueError("Expected a JPEG frame of at most 2 MiB")
    frame = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("JPEG could not be decoded")
    return InferenceResult.model_validate(runtime.process(frame, header.frame_id,
                                                          header.timestamp_ms)).model_dump()


async def send_error(ws: WebSocket, code: str, detail: str, frame_id: str | None = None):
    await ws.send_json({"type": "error", "code": code, "detail": detail, "frame_id": frame_id})


@app.websocket("/ws/squat")
async def squat_websocket(ws: WebSocket):
    origin = ws.headers.get("origin")
    client_host = ws.client.host if ws.client else ""
    if origin not in ALLOWED_ORIGINS and not (origin is None and client_host in ("127.0.0.1", "::1", "testclient")):
        await ws.close(code=1008, reason="Origin not allowed")
        return
    async with app.state.session_lock:
        if app.state.active_sessions >= MAX_SESSIONS:
            await ws.close(code=1013, reason="Too many sessions")
            return
        app.state.active_sessions += 1
    await ws.accept()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="spotter-squat")
    runtime = None
    loop = asyncio.get_running_loop()
    try:
        first = await ws.receive()
        if first["type"] == "websocket.disconnect":
            return
        try:
            start = json.loads(first.get("text") or "")
        except json.JSONDecodeError:
            start = None
        if not isinstance(start, dict) or start.get("type") != "start":
            await send_error(ws, "protocol", "Send a start JSON message first")
            return
        model_start = time.perf_counter()
        try:
            runtime = await loop.run_in_executor(executor, SquatSessionRuntime)
        except Exception as error:
            await send_error(ws, "model_unavailable", f"Could not initialize squat models: {error}")
            return
        await ws.send_json({"type": "ready", "session_id": runtime.session_id,
                            "exercise": "bodyweight_squat", "view": "side",
                            "model_initialization_ms": round((time.perf_counter() - model_start) * 1000, 2),
                            "models_ready": {"pose_lite": True, "depth": True, "back": True, "heel": True}})
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                break
            if message.get("bytes") is not None:
                await send_error(ws, "protocol", "Send a frame JSON header before binary JPEG")
                continue
            try:
                control = json.loads(message.get("text") or "")
            except json.JSONDecodeError:
                await send_error(ws, "protocol", "Invalid JSON control message")
                continue
            if not isinstance(control, dict):
                await send_error(ws, "protocol", "Control message must be a JSON object")
                continue
            kind = control.get("type")
            if kind == "end":
                await ws.send_json({"type": "ended", "session_id": runtime.session_id})
                break
            if kind == "reset":
                result = await loop.run_in_executor(executor, runtime.reset)
                await ws.send_json(result)
                continue
            if kind != "frame":
                await send_error(ws, "protocol", "Expected frame, reset or end")
                continue
            payload_message = await ws.receive()
            if payload_message["type"] == "websocket.disconnect":
                break
            payload = payload_message.get("bytes")
            if payload is None:
                await send_error(ws, "protocol", "Frame header must be followed by binary JPEG",
                                 str(control.get("frame_id", "")))
                continue
            try:
                header = FrameHeader.model_validate(control)
                result = await loop.run_in_executor(executor, decode_and_process, runtime, payload, header)
            except (ValidationError, ValueError) as error:
                await send_error(ws, "invalid_frame", str(error), str(control.get("frame_id", "")))
                continue
            except Exception as error:
                await send_error(ws, "inference_failed", f"Frame inference failed: {type(error).__name__}",
                                 str(control.get("frame_id", "")))
                continue
            await ws.send_json(result)
    except WebSocketDisconnect:
        pass
    finally:
        if runtime is not None:
            await loop.run_in_executor(executor, runtime.close)
        executor.shutdown(wait=True, cancel_futures=True)
        async with app.state.session_lock:
            app.state.active_sessions -= 1
