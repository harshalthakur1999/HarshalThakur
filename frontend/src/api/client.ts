const BASE = "";

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, options);
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      msg = err.detail || msg;
    } catch {
      // ignore non-json
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getOverview: () => request<any>("/api/overview"),
  getHealth: () => request<any>("/api/health"),
  loadSample: () => request<any>("/api/data/load-sample", { method: "POST" }),
  uploadFile: async (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<any>("/api/data/upload", { method: "POST", body: form });
  },
  getProfile: () => request<any>("/api/data/profile"),
  cleanData: (payload: any) =>
    request<any>("/api/data/clean", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  trainML: (payload: any) =>
    request<any>("/api/ml/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  predictML: (features: Record<string, any>) =>
    request<any>("/api/ml/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ features }),
    }),
  forecastSeries: (payload: any) =>
    request<any>("/api/ml/forecast", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  segmentCustomers: (n_clusters: number) =>
    request<any>("/api/ml/segment", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ n_clusters }),
    }),
  trainDL: (payload: any) =>
    request<any>("/api/dl/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  predictDL: (features: Record<string, any>) =>
    request<any>("/api/dl/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ features }),
    }),
  analyzeNLP: (text: string) =>
    request<any>("/api/nlp/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    }),
  getRagDocuments: () => request<any>("/api/rag/documents"),
  searchRAG: (query: string, top_k = 5) =>
    request<any>("/api/rag/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, top_k }),
    }),
  sendChat: (message: string) =>
    request<any>("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    }),
  getChatHistory: () => request<any>("/api/chat/history"),
  runAgent: (query: string, mode = "decision") =>
    request<any>("/api/agent/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, mode }),
    }),
  getRecommendations: () => request<any>("/api/agent/recommendations"),
  getEvaluation: () => request<any>("/api/evaluation/report"),
  getSettings: () => request<any>("/api/settings"),
  updateSettings: (payload: any) =>
    request<any>("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
};
