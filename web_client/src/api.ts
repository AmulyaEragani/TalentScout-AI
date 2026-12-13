import type { AssessmentSample, HistoryEntry, Preferences, ResearchState } from "./types";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, { credentials: "same-origin", headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) }, ...init });
  if (!response.ok) {
    const body = await response.json().catch(() => ({ detail: "Something went wrong. Please try again." }));
    throw new Error(typeof body.detail === "string" ? body.detail : "Please review your request and try again.");
  }
  return response.status === 204 ? (undefined as T) : response.json() as Promise<T>;
}
export const api = {
  config: () => request<{ currencies: string[]; live_mode: boolean; provider: string }>("/api/config"),
  start: (data: Record<string, unknown>) => request<ResearchState>("/api/research", { method: "POST", body: JSON.stringify(data) }),
  state: (id: string) => request<ResearchState>(`/api/research/${id}`),
  clarify: (id: string, answers: Record<string, string>) => request<ResearchState>(`/api/research/${id}/clarification`, { method: "POST", body: JSON.stringify(answers) }),
  approve: (id: string, data: Record<string, unknown>) => request<ResearchState>(`/api/research/${id}/approval`, { method: "POST", body: JSON.stringify(data) }),
  retrySkills: (id: string) => request<ResearchState>(`/api/research/${id}/retry-skills`, { method: "POST" }),
  preferences: () => request<Preferences>("/api/preferences"),
  savePreferences: (data: Partial<Preferences>) => request<Preferences>("/api/preferences", { method: "PUT", body: JSON.stringify(data) }),
  clearPreferences: () => request<void>("/api/preferences", { method: "DELETE" }),
  history: () => request<HistoryEntry[]>("/api/history"),
  historyReport: (id: string) => request<Record<string, unknown>>(`/api/history/${id}`),
  samples: () => request<AssessmentSample[]>("/api/samples"),
  sampleReport: (id: string) => request<Record<string, unknown>>(`/api/samples/${id}`),
  evidence: (id: string, query = "") => request<import("./types").Posting[]>(`/api/research/${id}/evidence?query=${encodeURIComponent(query)}`)
};
