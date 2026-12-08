import type {
  BatchResponse,
  CompareResponse,
  ExperimentsSummaryResponse,
  HealthResponse,
  PredictResponse,
  RegistryResponse,
} from "../types/api";

export const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      Accept: "application/json",
      ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    let detail = `Lỗi máy chủ (${res.status})`;
    try {
      const data = await res.json();
      if (typeof data?.detail === "string") {
        detail = data.detail;
      } else if (Array.isArray(data?.detail)) {
        detail = data.detail.map((item: { msg?: string }) => item.msg ?? "").filter(Boolean).join("; ");
      }
    } catch {
      // keep fallback message
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export const apiClient = {
  getHealth: () => requestJson<HealthResponse>("/api/v1/health"),
  getRegistry: () => requestJson<RegistryResponse>("/api/v1/registry"),
  getExperimentsSummary: () => requestJson<ExperimentsSummaryResponse>("/api/v1/experiments/summary"),
  predictSingle: (model_id: string, payload: Record<string, string | number | null>) =>
    requestJson<PredictResponse>("/api/v1/predict", {
      method: "POST",
      body: JSON.stringify({ model_id, payload }),
    }),
  predictCompare: (primary_model_id: string, payload: Record<string, string | number | null>) =>
    requestJson<CompareResponse>("/api/v1/predict/compare", {
      method: "POST",
      body: JSON.stringify({ primary_model_id, payload }),
    }),
  predictBatch: (file: File, model_id: string) => {
    const form = new FormData();
    form.append("file", file);
    form.append("model_id", model_id);
    return requestJson<BatchResponse>("/api/v1/predict/batch", {
      method: "POST",
      body: form,
    });
  },
};
