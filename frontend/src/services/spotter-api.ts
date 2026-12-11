export interface SpotterApiConfig {
  baseUrl: string;
  webSocketUrl: string;
}

export function getSpotterApiConfig(): SpotterApiConfig {
  return {
    baseUrl: import.meta.env["VITE_SPOTTER_API_URL"] || "http://127.0.0.1:8000",
    webSocketUrl: import.meta.env["VITE_SPOTTER_WS_URL"] || "ws://127.0.0.1:8000/ws/squat",
  };
}

export function sendFrame(
  socket: WebSocket,
  frameId: string,
  timestampMs: number,
  jpeg: Blob,
): void {
  if (socket.readyState !== WebSocket.OPEN) throw new Error("Backend connection is closed");
  socket.send(JSON.stringify({ type: "frame", frame_id: frameId, timestamp_ms: timestampMs }));
  socket.send(jpeg);
}
