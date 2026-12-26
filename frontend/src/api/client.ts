import { createParser } from "eventsource-parser";
import type {
  BadCaseListResponse,
  BadCaseVerifyRequest,
  BadCaseVerifyResponse,
  ChatRequest,
  ChatResponse,
  ChatResumeRequest,
  ChatStreamEvent,
  EvalBaselinePromoteResponse,
  EvalRunPayload,
  EvalRunResponse,
  FeedbackRequest,
  FeedbackResponse,
  GraphMermaidResponse,
  HealthResponse,
  KnowledgeAddDoc,
  KnowledgeMutationResponse,
  KnowledgeStatsResponse,
  MonitorResponse,
  RecentToolTracesResponse,
  ReflectionsListResponse,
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

async function requestText(
  baseUrl: string,
  path: string,
  init?: RequestInit
): Promise<string> {
  const normalizedBase = baseUrl.replace(/\/+$/, "");
  const url = `${normalizedBase}${path}`;
  const res = await fetch(url, init);
  if (!res.ok) {
    const detail = (await res.text().catch(() => "")) || res.statusText;
    throw new ApiError(res.status, detail || "请求失败");
  }
  return await res.text();
}

export const echoMindApi = {
  // ── 1. 健康检查与 LangGraph 拓扑 ───────────────────────────────────────────
  health: (baseUrl: string) => requestJson<HealthResponse>(baseUrl, "/health"),

  getGraphMermaid: (baseUrl: string) =>
    requestJson<GraphMermaidResponse>(baseUrl, "/graph/mermaid"),

  // ── 2. 对话、SSE 流式进度与人工审批恢复 ───────────────────────────────────
  chat: (baseUrl: string, body: ChatRequest) =>
    requestJson<ChatResponse>(baseUrl, "/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),

  resumeChat: (baseUrl: string, body: ChatResumeRequest) =>
    requestJson<ChatResponse>(baseUrl, "/chat/resume", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),

  /**
   * 基于开源 eventsource-parser + 原生 fetch ReadableStream 消费 POST /chat/stream。
   */
  chatStream: async (
    baseUrl: string,
    body: ChatRequest,
    onEvent: (evt: ChatStreamEvent) => void,
    signal?: AbortSignal
  ): Promise<ChatResponse> => {
    const normalizedBase = baseUrl.replace(/\/+$/, "");
    const res = await fetch(`${normalizedBase}/chat/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
    if (!res.ok || !res.body) {
      const detail = (await res.text().catch(() => "")) || res.statusText;
      throw new ApiError(res.status, detail || "流式请求失败");
    }

    let finalResponse: ChatResponse | null = null;
    const parser = createParser({
      onEvent: (msg) => {
        if (!msg.data) return;
        try {
          const parsed = JSON.parse(msg.data) as ChatStreamEvent;
          onEvent(parsed);
          if (parsed.event === "final" && parsed.data) {
            finalResponse = parsed.data as ChatResponse;
          }
        } catch {
          // ignore malformed partial frame
        }
      },
    });

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      parser.feed(decoder.decode(value, { stream: true }));
    }
    parser.reset({ consume: true });

    if (!finalResponse) {
      throw new ApiError(500, "流式响应未返回最终结果事件");
    }
    return finalResponse;
  },

  // ── 3. Reflexion 反馈、Bad Case 审核与反思经验库 ──────────────────────────
  submitFeedback: (baseUrl: string, body: FeedbackRequest) =>
    requestJson<FeedbackResponse>(baseUrl, "/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),

  listBadCases: (
    baseUrl: string,
    opts?: {
      priority?: string;
      status?: string;
      failure_reason?: string;
      limit?: number;
    }
  ) => {
    const params = new URLSearchParams();
    if (opts?.priority && opts.priority !== "all") params.set("priority", opts.priority);
    if (opts?.status && opts.status !== "all") params.set("status", opts.status);
    if (opts?.failure_reason && opts.failure_reason !== "all") {
      params.set("failure_reason", opts.failure_reason);
    }
    if (opts?.limit) params.set("limit", String(opts.limit));
    const qs = params.toString();
    return requestJson<BadCaseListResponse>(
      baseUrl,
      `/bad-cases${qs ? `?${qs}` : ""}`
    );
  },

  verifyBadCase: (
    baseUrl: string,
    caseId: string,
    body: BadCaseVerifyRequest
  ) =>
    requestJson<BadCaseVerifyResponse>(
      baseUrl,
      `/bad-cases/${encodeURIComponent(caseId)}/verify`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }
    ),

  listReflections: (baseUrl: string, agentType?: string, limit = 50) => {
    const params = new URLSearchParams({ limit: String(limit) });
    if (agentType && agentType !== "all") {
      params.set("agent_type", agentType);
    }
    return requestJson<ReflectionsListResponse>(
      baseUrl,
      `/reflections?${params.toString()}`
    );
  },

  // ── 4. 动态 Skills ────────────────────────────────────────────────────────
  getSkills: (baseUrl: string) => requestJson<SkillsResponse>(baseUrl, "/skills"),

  reloadSkills: (baseUrl: string) =>
    requestJson<SkillsResponse>(baseUrl, "/skills/reload", { method: "POST" }),

  // ── 5. 监控、Prometheus 指标与工具轨迹 ────────────────────────────────────
  getMonitor: (baseUrl: string) =>
    requestJson<MonitorResponse>(baseUrl, "/monitor"),

  getMetricsText: (baseUrl: string) => requestText(baseUrl, "/metrics"),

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

  // ── 6. Milvus 分层知识库 ──────────────────────────────────────────────────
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

  // ── 7. 自动化评测与基线晋升 ───────────────────────────────────────────────
  runEval: (baseUrl: string, payload?: EvalRunPayload) =>
    requestJson<EvalRunResponse>(baseUrl, "/eval/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: payload ? JSON.stringify(payload) : undefined,
    }),

  promoteEvalBaseline: (baseUrl: string) =>
    requestJson<EvalBaselinePromoteResponse>(
      baseUrl,
      "/eval/baseline/promote",
      { method: "POST" }
    ),
};
