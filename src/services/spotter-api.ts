export interface SpotterApiConfig {
  baseUrl: string;
}

// Set VITE_API_BASE_URL when the separately developed FastAPI service is ready.
// No demo screen calls a backend or claims to run live inference.
export function getSpotterApiConfig(): SpotterApiConfig | null {
  const baseUrl = import.meta.env["VITE_API_BASE_URL"];
  return baseUrl ? { baseUrl } : null;
}