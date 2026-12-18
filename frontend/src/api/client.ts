import type {
  ChatRequest,
  ChatResponse,
  EvalRunPayload,
  EvalRunResponse,
  HealthResponse,
  KnowledgeAddDoc,
  KnowledgeMutationResponse,
  KnowledgeStatsResponse,
  MonitorResponse,
  RecentToolTracesResponse,
  SearchResponse,
  SkillsResponse,
  ToolTraceResponse,
} from "../types/echomind";

const STORAGE_KEY = "zhilu_api_base";
const LEGACY_STORAGE_KEY = "echomind_api_base";

export function getSavedApiBase(): string {
  try {
    return (
      localStorage.getItem(STORAGE_KEY) ||
      localStorage.getItem(LEGACY_STORAGE_KEY) ||
      "/api"
    );
  } catch {
    return "/api";
  }
}

export function saveApiBase(url: string): void {
  try {
    localStorage.setItem(STORAGE_KEY, url.trim() || "/api");
  } catch {
    // ignore storage errors
  }
}

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(`HTTP ${status}: ${detail}`);
    this.status = status;
    this.detail = detail;
  }
}

async function requestJson<T>(
  baseUrl: string,
  path: string,
  init?: RequestInit
): Promise<T> {
  const normalizedBase = baseUrl.replace(/\/+$/, "");
  const url = `${normalizedBase}${path}`;
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const payload = await res.json();
      detail = payload?.detail || JSON.stringify(payload);
    } catch {
      try {
        detail = await res.text();
      } catch {
        // ignore
      }
    }
    throw new ApiError(res.status, detail || "请求失败");
  }
  return (await res.json()) as T;
}

export const echoMindApi = {
  health: (baseUrl: string) => requestJson<HealthResponse>(baseUrl, "/health"),

  chat: (baseUrl: string, body: ChatRequest) =>
    requestJson<ChatResponse>(baseUrl, "/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),

  getSkills: (baseUrl: string) => requestJson<SkillsResponse>(baseUrl, "/skills"),

  reloadSkills: (baseUrl: string) =>
    requestJson<SkillsResponse>(baseUrl, "/skills/reload", { method: "POST" }),

  getMonitor: (baseUrl: string) =>
    requestJson<MonitorResponse>(baseUrl, "/monitor"),

  getToolTrace: (baseUrl: string, requestId: string) =>
    requestJson<ToolTraceResponse>(
      baseUrl,
      `/trace/tool/${encodeURIComponent(requestId)}`
    ),

  getRecentToolTraces: (baseUrl: string, limit = 20) =>
    requestJson<RecentToolTracesResponse>(
      baseUrl,
      `/trace/tools?limit=${encodeURIComponent(String(limit))}`
    ),

  searchKnowledge: (
    baseUrl: string,
    query: string,
    topK = 5,
    layer?: string,
    subject?: string
  ) => {
    const params = new URLSearchParams({
      query,
      top_k: String(topK),
    });
    if (layer && layer !== "all") {
      params.set("layer", layer);
    }
    if (subject && subject.trim() && subject !== "全部") {
      params.set("subject", subject.trim());
    }
    return requestJson<SearchResponse>(baseUrl, `/search?${params.toString()}`, {
      method: "POST",
    });
  },

  getKnowledgeStats: (baseUrl: string) =>
    requestJson<KnowledgeStatsResponse>(baseUrl, "/knowledge/stats"),

  addKnowledge: (baseUrl: string, documents: KnowledgeAddDoc[]) =>
    requestJson<KnowledgeMutationResponse>(baseUrl, "/knowledge/add", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ documents }),
    }),

  uploadKnowledge: (
    baseUrl: string,
    file: File,
    layer = "textbook",
    subject = "通用"
  ) => {
    const formData = new FormData();
    formData.append("file", file);
    const params = new URLSearchParams({
      layer,
      subject: subject.trim() || "通用",
    });
    return requestJson<KnowledgeMutationResponse>(
      baseUrl,
      `/knowledge/upload?${params.toString()}`,
      {
        method: "POST",
        body: formData,
      }
    );
  },

  runEval: (baseUrl: string, payload?: EvalRunPayload) =>
    requestJson<EvalRunResponse>(baseUrl, "/eval/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: payload ? JSON.stringify(payload) : undefined,
    }),
};
