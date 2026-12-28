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
  TaskStateResponse,
  ToolTraceResponse,
} from "../types/echomind";

const STORAGE_KEY = "zhilu_api_base";
const LEGACY_STORAGE_KEY = "echomind_api_base";

/**
 * 校验并归一化后端 API 地址：
 * 仅允许同源相对路径（如 /api）、当前站点同源地址或本机开发地址（localhost / 127.0.0.1），
 * 防止 localStorage 被篡改后把学生对话或上传文件外泄至任意第三方域名。
 */
export function sanitizeApiBase(raw: string | null | undefined): string {
  const val = (raw || "").trim();
  if (!val) return "/api";
  if (val.startsWith("/") && !val.startsWith("//")) {
    return val.replace(/\/+$/, "") || "/api";
  }
  try {
    const parsed = new URL(val);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return "/api";
    }
    const host = parsed.hostname.toLowerCase();
    const isLocal = host === "localhost" || host === "127.0.0.1" || host === "[::1]";
    const isSameOrigin =
      typeof window !== "undefined" && parsed.origin === window.location.origin;
    if (isLocal || isSameOrigin) {
      return val.replace(/\/+$/, "");
    }
  } catch {
    // invalid URL -> fallback
  }
  return "/api";
}

export function getSavedApiBase(): string {
  try {
    const saved =
      localStorage.getItem(STORAGE_KEY) ||
      localStorage.getItem(LEGACY_STORAGE_KEY) ||
      "/api";
    return sanitizeApiBase(saved);
  } catch {
    return "/api";
  }
}

export function saveApiBase(url: string): string {
  const safe = sanitizeApiBase(url);
  try {
    localStorage.setItem(STORAGE_KEY, safe);
  } catch {
    // ignore storage errors
  }
  return safe;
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
  const normalizedBase = sanitizeApiBase(baseUrl);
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
  const normalizedBase = sanitizeApiBase(baseUrl);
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
  health: (baseUrl: string, signal?: AbortSignal) =>
    requestJson<HealthResponse>(baseUrl, "/health", { signal }),

  getGraphMermaid: (baseUrl: string, signal?: AbortSignal) =>
    requestJson<GraphMermaidResponse>(baseUrl, "/graph/mermaid", { signal }),

  // ── 2. 对话、SSE 流式进度与人工审批恢复 ───────────────────────────────────
  chat: (baseUrl: string, body: ChatRequest, signal?: AbortSignal) =>
    requestJson<ChatResponse>(baseUrl, "/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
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
    const normalizedBase = sanitizeApiBase(baseUrl);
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
    let streamError: string | null = null;
    const parser = createParser({
      onEvent: (msg) => {
        if (!msg.data) return;
        try {
          const parsed = JSON.parse(msg.data) as ChatStreamEvent;
          onEvent(parsed);
          if (parsed.event === "final" && parsed.data) {
            finalResponse = parsed.data as ChatResponse;
          } else if (parsed.event === "error") {
            streamError = String(parsed.message || "流式服务端发生异常");
          }
        } catch {
          // ignore malformed partial frame
        }
      },
    });

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        parser.feed(decoder.decode(value, { stream: true }));
      }
      const tail = decoder.decode();
      if (tail) {
        parser.feed(tail);
      }
      parser.reset({ consume: true });
    } finally {
      reader.releaseLock();
    }

    if (streamError) {
      throw new ApiError(500, streamError);
    }
    if (!finalResponse) {
      throw new ApiError(500, "流式响应未返回最终结果事件");
    }
    return finalResponse;
  },

  // ── 2b. 第二层：跨轮结构化任务状态（Task State）───────────────────────────
  getTaskState: (
    baseUrl: string,
    convId: string,
    userId = "student_01",
    signal?: AbortSignal
  ) =>
    requestJson<TaskStateResponse>(
      baseUrl,
      `/task-state/${encodeURIComponent(convId)}?user_id=${encodeURIComponent(userId)}`,
      { signal }
    ),

  resetTaskState: (baseUrl: string, convId: string, userId = "student_01") =>
    requestJson<{ user_id: string; conv_id: string; cleared: boolean }>(
      baseUrl,
      `/task-state/${encodeURIComponent(convId)}?user_id=${encodeURIComponent(userId)}`,
      { method: "DELETE" }
    ),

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
    },
    signal?: AbortSignal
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
      `/bad-cases${qs ? `?${qs}` : ""}`,
      { signal }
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

  listReflections: (
    baseUrl: string,
    agentType?: string,
    limit = 50,
    signal?: AbortSignal
  ) => {
    const params = new URLSearchParams({ limit: String(limit) });
    if (agentType && agentType !== "all") {
      params.set("agent_type", agentType);
    }
    return requestJson<ReflectionsListResponse>(
      baseUrl,
      `/reflections?${params.toString()}`,
      { signal }
    );
  },

  // ── 4. 动态 Skills ────────────────────────────────────────────────────────
  getSkills: (baseUrl: string, signal?: AbortSignal) =>
    requestJson<SkillsResponse>(baseUrl, "/skills", { signal }),

  reloadSkills: (baseUrl: string) =>
    requestJson<SkillsResponse>(baseUrl, "/skills/reload", { method: "POST" }),

  // ── 5. 监控、Prometheus 指标与工具轨迹 ────────────────────────────────────
  getMonitor: (baseUrl: string, signal?: AbortSignal) =>
    requestJson<MonitorResponse>(baseUrl, "/monitor", { signal }),

  getMetricsText: (baseUrl: string, signal?: AbortSignal) =>
    requestText(baseUrl, "/metrics", { signal }),

  getToolTrace: (baseUrl: string, requestId: string) =>
    requestJson<ToolTraceResponse>(
      baseUrl,
      `/trace/tool/${encodeURIComponent(requestId)}`
    ),

  getRecentToolTraces: (baseUrl: string, limit = 20, signal?: AbortSignal) =>
    requestJson<RecentToolTracesResponse>(
      baseUrl,
      `/trace/tools?limit=${encodeURIComponent(String(limit))}`,
      { signal }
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

  getKnowledgeStats: (baseUrl: string, signal?: AbortSignal) =>
    requestJson<KnowledgeStatsResponse>(baseUrl, "/knowledge/stats", { signal }),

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
