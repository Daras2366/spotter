import { useCallback, useEffect, useRef, useState } from "react";

import { getSpotterApiConfig, sendFrame } from "@/services/spotter-api";
import type { LiveConnectionState, SquatInferenceResult } from "@/types/spotter";
import type { RecordedSession } from "@/types/spotter";
import { SessionRecorder, saveSession } from "@/lib/session-record";
import { VoiceFeedback } from "@/lib/voice-feedback";

const TARGET_FPS = 15;
const MAX_CAPTURE_WIDTH = 640;
const MAX_CAPTURE_HEIGHT = 480;

type ServerMessage =
  | { type: "ready"; session_id: string }
  | { type: "result"; frame_id: string }
  | { type: "reset"; session_id: string }
  | { type: "ended" }
  | { type: "error"; code: string; detail: string; frame_id?: string };

export function useSquatSession() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const socketRef = useRef<WebSocket | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const captureTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const videoCallbackRef = useRef<number | null>(null);
  const durationTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const generationRef = useRef(0);
  const startingRef = useRef(false);
  const readyRef = useRef(false);
  const inFlightRef = useRef(false);
  const resetPendingRef = useRef(false);
  const endingRef = useRef(false);
  const endTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const sequenceRef = useRef(0);
  const lastSubmitRef = useRef(0);
  const lastFrameTimestampRef = useRef(-1);
  const sentAtRef = useRef(0);
  const startedAtRef = useRef(0);
  const receiptsRef = useRef<number[]>([]);
  const [state, setState] = useState<LiveConnectionState>("idle");
  const [result, setResult] = useState<SquatInferenceResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [inferenceFps, setInferenceFps] = useState(0);
  const [responseLatencyMs, setResponseLatencyMs] = useState<number | null>(null);
  const [skippedFrames, setSkippedFrames] = useState(0);
  const [cameras, setCameras] = useState<MediaDeviceInfo[]>([]);
  const [cameraId, setCameraId] = useState("");
  const [mirrored, setMirrored] = useState(true);
  const mirrorChosenRef = useRef(false);
  const chooseMirrored = useCallback((value: boolean) => {
    mirrorChosenRef.current = true;
    setMirrored(value);
  }, []);
  const [voiceEnabled, setVoiceEnabled] = useState(false);
  const [announceReps, setAnnounceReps] = useState(false);
  const [summary, setSummary] = useState<RecordedSession | null>(null);
  const [saveFailed, setSaveFailed] = useState(false);
  const recorderRef = useRef<SessionRecorder | null>(null);
  const voiceRef = useRef<VoiceFeedback | null>(null);
  const voiceEnabledRef = useRef(false);
  const announceRepsRef = useRef(false);
  voiceEnabledRef.current = voiceEnabled;
  announceRepsRef.current = announceReps;

  useEffect(() => {
    if (!voiceEnabled) voiceRef.current?.cancel();
  }, [voiceEnabled]);

  const dispose = useCallback(() => {
    generationRef.current += 1;
    if (captureTimerRef.current) clearTimeout(captureTimerRef.current);
    if (videoCallbackRef.current !== null && videoRef.current?.cancelVideoFrameCallback) {
      videoRef.current.cancelVideoFrameCallback(videoCallbackRef.current);
    }
    videoCallbackRef.current = null;
    if (durationTimerRef.current) clearInterval(durationTimerRef.current);
    if (endTimerRef.current) clearTimeout(endTimerRef.current);
    endTimerRef.current = null;
    captureTimerRef.current = null;
    durationTimerRef.current = null;
    readyRef.current = false;
    inFlightRef.current = false;
    resetPendingRef.current = false;
    endingRef.current = false;
    const socket = socketRef.current;
    socketRef.current = null;
    if (socket && socket.readyState === WebSocket.OPEN) {
      try {
        socket.send(JSON.stringify({ type: "end" }));
      } catch {
        /* Connection closed while ending. */
      }
    }
    socket?.close();
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    startingRef.current = false;
    voiceRef.current?.cancel();
  }, []);

  useEffect(() => () => dispose(), [dispose]);

  const finishSession = useCallback(() => {
    const record = recorderRef.current?.finish(Date.now()) ?? null;
    recorderRef.current = null;
    if (record) {
      setSummary(record);
      setSaveFailed(!saveSession(record));
    }
    dispose();
    setResult(null);
    setError(null);
    setElapsedSeconds(0);
    setInferenceFps(0);
    setResponseLatencyMs(null);
    setSkippedFrames(0);
    setState("idle");
  }, [dispose]);

  const stop = useCallback(() => {
    if (endingRef.current) return;
    endingRef.current = true;
    setState("ending");
    if (captureTimerRef.current) clearTimeout(captureTimerRef.current);
    if (videoCallbackRef.current !== null && videoRef.current?.cancelVideoFrameCallback)
      videoRef.current.cancelVideoFrameCallback(videoCallbackRef.current);
    videoCallbackRef.current = null;
    if (inFlightRef.current && readyRef.current) {
      endTimerRef.current = setTimeout(finishSession, 2000);
    } else {
      finishSession();
    }
  }, [finishSession]);

  const start = useCallback(async () => {
    if (startingRef.current || socketRef.current || streamRef.current) return;
    startingRef.current = true;
    endingRef.current = false;
    const generation = ++generationRef.current;
    setError(null);
    setResult(null);
    setSummary(null);
    setSaveFailed(false);
    recorderRef.current = null;
    voiceRef.current?.reset();
    setElapsedSeconds(0);
    setInferenceFps(0);
    setSkippedFrames(0);
    receiptsRef.current = [];
    lastSubmitRef.current = 0;
    lastFrameTimestampRef.current = -1;
    sequenceRef.current = 0;
    setState("requesting_camera");
    try {
      if (!navigator.mediaDevices?.getUserMedia)
        throw new Error("Camera access is unavailable in this browser or context.");
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          ...(cameraId ? { deviceId: { exact: cameraId } } : {}),
          width: { ideal: MAX_CAPTURE_WIDTH },
          height: { ideal: MAX_CAPTURE_HEIGHT },
          frameRate: { ideal: 30 },
        },
      });
      if (generation !== generationRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      streamRef.current = stream;
      const track = stream.getVideoTracks()[0];
      const cameraLabel = track?.label ?? "";
      if (!mirrorChosenRef.current)
        setMirrored(
          track?.getSettings().facingMode === "user" ||
            (!track?.getSettings().facingMode &&
              !/rear|back|environment|external|usb/i.test(cameraLabel)),
        );
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
        if (!videoRef.current.requestVideoFrameCallback) {
          throw new Error(
            "This browser cannot identify new camera frames. Use a browser with requestVideoFrameCallback support.",
          );
        }
      }
      const devices = await navigator.mediaDevices.enumerateDevices();
      if (generation !== generationRef.current) return;
      setCameras(devices.filter((device) => device.kind === "videoinput"));
      setState("connecting");
      const socket = new WebSocket(getSpotterApiConfig().webSocketUrl);
      socketRef.current = socket;

      const scheduleCapture = () => {
        if (captureTimerRef.current) clearTimeout(captureTimerRef.current);
        const remaining = 1000 / TARGET_FPS - (performance.now() - lastSubmitRef.current);
        captureTimerRef.current = setTimeout(
          () => {
            if (generation !== generationRef.current || !videoRef.current) return;
            videoCallbackRef.current = videoRef.current.requestVideoFrameCallback(
              (_now, metadata) => {
                videoCallbackRef.current = null;
                capture(Math.floor(metadata.presentationTime));
              },
            );
          },
          Math.max(0, remaining),
        );
      };

      const capture = (frameTimestampMs: number) => {
        if (
          generation !== generationRef.current ||
          !readyRef.current ||
          inFlightRef.current ||
          resetPendingRef.current ||
          socket.readyState !== WebSocket.OPEN
        )
          return;
        const video = videoRef.current;
        if (
          !video ||
          video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA ||
          !video.videoWidth ||
          !video.videoHeight
        ) {
          captureTimerRef.current = setTimeout(scheduleCapture, 50);
          return;
        }
        if (frameTimestampMs <= lastFrameTimestampRef.current) {
          scheduleCapture();
          return;
        }
        const scale = Math.min(
          1,
          MAX_CAPTURE_WIDTH / video.videoWidth,
          MAX_CAPTURE_HEIGHT / video.videoHeight,
        );
        const canvas = document.createElement("canvas");
        canvas.width = Math.round(video.videoWidth * scale);
        canvas.height = Math.round(video.videoHeight * scale);
        const context = canvas.getContext("2d");
        if (!context) {
          setError("Browser canvas capture is unavailable.");
          setState("error");
          dispose();
          return;
        }
        context.drawImage(video, 0, 0, canvas.width, canvas.height);
        inFlightRef.current = true;
        canvas.toBlob(
          (blob) => {
            if (generation !== generationRef.current) return;
            if (endingRef.current) {
              inFlightRef.current = false;
              finishSession();
              return;
            }
            if (!blob) {
              inFlightRef.current = false;
              scheduleCapture();
              return;
            }
            const now = performance.now();
            if (lastSubmitRef.current) {
              setSkippedFrames(
                (count) =>
                  count +
                  Math.max(0, Math.floor(((now - lastSubmitRef.current) * TARGET_FPS) / 1000) - 1),
              );
            }
            const frameId = String(++sequenceRef.current);
            try {
              sendFrame(socket, frameId, frameTimestampMs, blob);
              sentAtRef.current = now;
              lastSubmitRef.current = now;
              lastFrameTimestampRef.current = frameTimestampMs;
            } catch (sendError) {
              inFlightRef.current = false;
              setError(
                sendError instanceof Error ? sendError.message : "Could not send camera frame.",
              );
              setState("backend_unavailable");
              dispose();
            }
          },
          "image/jpeg",
          0.78,
        );
      };

      socket.onopen = () => {
        if (generation !== generationRef.current) return;
        setState("loading_models");
        socket.send(JSON.stringify({ type: "start" }));
      };
      socket.onmessage = (event: MessageEvent<string>) => {
        if (generation !== generationRef.current) return;
        let message: ServerMessage;
        try {
          message = JSON.parse(event.data) as ServerMessage;
        } catch {
          setError("Backend sent an invalid response.");
          setState("error");
          dispose();
          return;
        }
        if (message.type === "ready") {
          readyRef.current = true;
          startedAtRef.current = Date.now();
          recorderRef.current = new SessionRecorder(
            message.session_id,
            new Date(startedAtRef.current).toISOString(),
            startedAtRef.current,
          );
          durationTimerRef.current = setInterval(
            () => setElapsedSeconds(Math.floor((Date.now() - startedAtRef.current) / 1000)),
            1000,
          );
          setState("waiting_for_position");
          scheduleCapture();
        } else if (message.type === "result") {
          inFlightRef.current = false;
          if (endingRef.current) {
            recorderRef.current?.add(message as SquatInferenceResult);
            finishSession();
            return;
          }
          if (resetPendingRef.current) {
            socket.send(JSON.stringify({ type: "reset" }));
            return;
          }
          const inference = message as SquatInferenceResult;
          recorderRef.current?.add(inference);
          if (
            voiceEnabledRef.current &&
            typeof window !== "undefined" &&
            "speechSynthesis" in window &&
            "SpeechSynthesisUtterance" in window
          ) {
            voiceRef.current ??= new VoiceFeedback(
              window.speechSynthesis,
              (text) => new SpeechSynthesisUtterance(text),
            );
            voiceRef.current.accept(inference, Date.now(), announceRepsRef.current);
          }
          setResult(inference);
          setResponseLatencyMs(Math.round(performance.now() - sentAtRef.current));
          const receipts = [...receiptsRef.current, performance.now()].slice(-20);
          receiptsRef.current = receipts;
          if (receipts.length > 1)
            setInferenceFps(
              Math.round(
                (((receipts.length - 1) * 1000) / (receipts.at(-1)! - receipts[0]!)) * 10,
              ) / 10,
            );
          setState(
            inference.pose_detected
              ? inference.view_status.startsWith("SIDE_")
                ? "tracking"
                : "waiting_for_position"
              : "tracking_lost",
          );
          scheduleCapture();
        } else if (message.type === "reset") {
          resetPendingRef.current = false;
          voiceRef.current?.reset();
          receiptsRef.current = [];
          lastSubmitRef.current = 0;
          setInferenceFps(0);
          setResponseLatencyMs(null);
          setSkippedFrames(0);
          recorderRef.current = new SessionRecorder(
            `${message.session_id}:${Date.now()}`,
            new Date().toISOString(),
            Date.now(),
          );
          setResult(null);
          setElapsedSeconds(0);
          startedAtRef.current = Date.now();
          setState("waiting_for_position");
          scheduleCapture();
        } else if (message.type === "error") {
          inFlightRef.current = false;
          if (endingRef.current) {
            finishSession();
            return;
          }
          if (message.code === "invalid_frame") {
            setError(message.detail);
            scheduleCapture();
          } else {
            setError(message.detail);
            setState(message.code === "model_unavailable" ? "backend_unavailable" : "error");
            dispose();
          }
        }
      };
      socket.onerror = () => {
        if (generation !== generationRef.current) return;
        if (endingRef.current) {
          finishSession();
          return;
        }
        setError("Cannot reach the local Spotter backend at 127.0.0.1:8000.");
        setState("backend_unavailable");
        dispose();
      };
      socket.onclose = () => {
        if (generation !== generationRef.current) return;
        if (endingRef.current) {
          finishSession();
          return;
        }
        setError(
          "Session connection was interrupted. The previous count is shown for reference; starting again begins a new session.",
        );
        setState("backend_unavailable");
        dispose();
      };
    } catch (startError) {
      if (generation !== generationRef.current) return;
      setError(
        startError instanceof Error
          ? startError.message
          : "Camera permission or connection failed.",
      );
      setState("error");
      dispose();
    } finally {
      startingRef.current = false;
    }
  }, [cameraId, dispose, finishSession]);

  const reset = useCallback(() => {
    if (!readyRef.current || !socketRef.current || socketRef.current.readyState !== WebSocket.OPEN)
      return;
    if (captureTimerRef.current) clearTimeout(captureTimerRef.current);
    resetPendingRef.current = true;
    voiceRef.current?.cancel();
    if (!inFlightRef.current) socketRef.current.send(JSON.stringify({ type: "reset" }));
  }, []);

  return {
    videoRef,
    state,
    result,
    error,
    elapsedSeconds,
    inferenceFps,
    responseLatencyMs,
    skippedFrames,
    cameras,
    cameraId,
    setCameraId,
    mirrored,
    setMirrored: chooseMirrored,
    voiceEnabled,
    setVoiceEnabled,
    announceReps,
    setAnnounceReps,
    summary,
    saveFailed,
    start,
    stop,
    reset,
    active: !!streamRef.current,
    targetFps: TARGET_FPS,
  };
}
