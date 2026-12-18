import { useState } from "react";
import {
  Activity,
  Bot,
  Brain,
  Cpu,
  Database,
  Layers,
  RefreshCw,
  Send,
  ShieldAlert,
  Sparkles,
  User,
  Wrench,
} from "lucide-react";
import { AgentCore3D } from "../components/AgentCore3D";
import { TiltCard3D } from "../components/TiltCard3D";
import { echoMindApi } from "../api/client";
import { buildMockChatResponse } from "../api/mockData";
import type { AgentStat, ChatResponse, ToolTraceRecord } from "../types/echomind";

interface ChatMessageItem {
  id: string;
  role: "user" | "assistant";
  content: string;
  meta?: ChatResponse;
  error?: string;
}

interface ChatStudioPageProps {
  apiBase: string;
  demoMode: boolean;
  agentStats: Record<string, AgentStat>;
  onNewTrace?: (trace: ToolTraceRecord) => void;
}

const EDUCATION_AGENTS: Array<{ key: string; label: string; color: string }> = [
  { key: "general", label: "导诊", color: "#38bdf8" },
  { key: "knowledge_qa", label: "答疑", color: "#818cf8" },
  { key: "homework_tutor", label: "作业", color: "#34d399" },
  { key: "study_plan", label: "计划", color: "#fbbf24" },
  { key: "exam_consult", label: "考纲", color: "#c084fc" },
  { key: "course_recommend", label: "选课", color: "#2dd4bf" },
  { key: "escalation", label: "班主任", color: "#fb7185" },
];

const AGENT_LABEL_MAP: Record<string, string> = {
  general: "导诊 General",
  knowledge_qa: "答疑 QA",
  homework_tutor: "作业 Tutor",
  study_plan: "计划 Plan",
  exam_consult: "考纲 Exam",
  course_recommend: "选课 Course",
  escalation: "班主任 Handoff",
};

const LAYER_LABELS: Record<string, string> = {
  textbook: "教材核心层 (textbook)",
  homework_bank: "作业错题库 (homework_bank)",
  exam_guide: "考纲攻略层 (exam_guide)",
  course_catalog: "课程目录层 (course_catalog)",
};

const SOURCE_LABELS: Record<string, string> = {
  llm: "LLM Few-shot (70%)",
  embedding: "Embedding 向量 (20%)",
  pattern: "规则关键词 (10%)",
};

const ENTITY_LABELS: Record<string, string> = {
  subject: "学科",
  grade_level: "学段",
  exam_type: "目标考试",
  topic: "知识点",
  timeframe: "学习周期",
  difficulty: "基础水平",
};

const SAMPLE_PROMPTS = [
  "我高数导数总做错，先讲一下导数几何意义，再帮我制定一个两周每天 2 小时的提分计划",
  "这道动态规划 0-1 背包作业题我没思路，能分步提示一下，顺便推荐一门刷题课吗？",
  "考研计算机 408 考哪些科目和分值占比？60 天冲刺阶段怎么安排？",
  "学习压力很大而且需要教务调班，请立刻转人工班主任老师！",
];

function createConvId() {
  return `conv-${Math.random().toString(36).slice(2, 9)}`;
}

export function ChatStudioPage({
  apiBase,
  demoMode,
  agentStats,
  onNewTrace,
}: ChatStudioPageProps) {
  const [userId, setUserId] = useState("student_01");
  const [convId, setConvId] = useState<string>(createConvId);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [selectedAgent, setSelectedAgent] = useState<string | null>("knowledge_qa");
  const [lastMeta, setLastMeta] = useState<ChatResponse | null>(null);
  const [inspectedTrace, setInspectedTrace] = useState<ToolTraceRecord | null>(null);
  const [traceLoading, setTraceLoading] = useState(false);
  const [messages, setMessages] = useState<ChatMessageItem[]>([
    {
      id: "welcome",
      role: "assistant",
      content:
        "欢迎来到「知路 ZhiLu v3.0」多 Agent 智能教育辅导平台。核心链路已升级为：三层学情记忆（Redis 工作记忆/画像 + Milvus 情景记忆）→ 三路融合意图识别 → 意图门控 Milvus 2.5+ Dense+BM25 混合检索 RAG → 7 大教育专职 Agent 并行协同。点击下方快捷场景或左侧 3D 节点即可体验。",
    },
  ]);

  const sendMessage = async (textOverride?: string) => {
    const messageText = (textOverride ?? input).trim();
    if (!messageText || sending) return;

    const userMsgId = `u-${Date.now()}`;
    setMessages((prev) => [
      ...prev,
      { id: userMsgId, role: "user", content: messageText },
    ]);
    if (!textOverride) setInput("");
    setSending(true);
    setInspectedTrace(null);

    try {
      let res: ChatResponse;
      if (demoMode) {
        await new Promise((r) => setTimeout(r, 480));
        const mock = buildMockChatResponse(messageText, convId);
        res = mock.response;
        onNewTrace?.(mock.trace);
        setInspectedTrace(mock.trace);
      } else {
        res = await echoMindApi.chat(apiBase, {
          message: messageText,
          user_id: userId.trim() || "student_01",
          conv_id: convId,
        });
      }

      setConvId(res.conv_id);
      setLastMeta(res);
      setSelectedAgent(res.primary_agent || res.agent_type);
      setMessages((prev) => [
        ...prev,
        {
          id: `a-${Date.now()}`,
          role: "assistant",
          content: res.response,
          meta: res,
        },
      ]);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "请求失败";
      setMessages((prev) => [
        ...prev,
        {
          id: `err-${Date.now()}`,
          role: "assistant",
          content:
            "调用后端 /chat 失败。请确认后端服务、Redis / Milvus 以及 .env 中的 API Key 已就绪，或切换右上角「离线 3D 演示」体验交互。",
          error: msg,
        },
      ]);
    } finally {
      setSending(false);
    }
  };

  const handleLoadTrace = async (requestId: string) => {
    if (!requestId || demoMode) return;
    setTraceLoading(true);
    try {
      const res = await echoMindApi.getToolTrace(apiBase, requestId);
      if (res.found && "request_id" in res.trace) {
        setInspectedTrace(res.trace as ToolTraceRecord);
      }
    } catch {
      // ignore
    } finally {
      setTraceLoading(false);
    }
  };

  const selectedKey = selectedAgent || lastMeta?.primary_agent || "knowledge_qa";
  const selectedStat =
    agentStats[`${selectedKey}_0`] ||
    Object.entries(agentStats).find(([k]) => k.startsWith(selectedKey))?.[1];

  return (
    <div className="studio-grid">
      {/* Left: 3D Neural Core + Selected Education Agent Contract */}
      <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
        <div className="glass-panel" style={{ padding: 14 }}>
          <AgentCore3D
            isThinking={sending}
            primaryAgent={lastMeta?.primary_agent || lastMeta?.agent_type}
            supportingAgents={lastMeta?.supporting_agents || []}
            escalated={Boolean(lastMeta?.escalated)}
            intent={lastMeta?.intent}
            agentStats={agentStats}
            selectedAgent={selectedAgent}
            onSelectAgent={(key) => setSelectedAgent(key)}
          />
        </div>

        <TiltCard3D style={{ width: "100%" }}>
          <div style={{ padding: 18 }}>
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                gap: 10,
                marginBottom: 12,
                flexWrap: "wrap",
              }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <Cpu size={18} color="#38bdf8" />
                <span className="font-display" style={{ fontSize: 15, fontWeight: 600 }}>
                  教育导师节点契约 · {AGENT_LABEL_MAP[selectedKey] || selectedKey.toUpperCase()}
                </span>
              </div>
              <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
                {EDUCATION_AGENTS.map((item) => (
                  <button
                    key={item.key}
                    type="button"
                    className="btn-ghost"
                    style={{
                      padding: "4px 9px",
                      fontSize: 11,
                      gap: 5,
                      borderColor:
                        selectedKey === item.key ? item.color : undefined,
                      background:
                        selectedKey === item.key ? "rgba(56,189,248,0.16)" : undefined,
                    }}
                    onClick={() => setSelectedAgent(item.key)}
                  >
                    <span
                      style={{
                        width: 6,
                        height: 6,
                        borderRadius: "50%",
                        background: item.color,
                        boxShadow: `0 0 6px ${item.color}`,
                      }}
                    />
                    {item.label}
                  </button>
                ))}
              </div>
            </div>

            {selectedStat ? (
              <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                <div style={{ color: "var(--text-secondary)", fontSize: 13 }}>
                  {selectedStat.role || "教育智能体专员"} · 模型：
                  <span className="font-mono" style={{ color: "#7dd3fc" }}>
                    {selectedStat.model}
                  </span>
                </div>

                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns: "repeat(4, minmax(0, 1fr))",
                    gap: 10,
                  }}
                >
                  <div className="glass-subcard" style={{ padding: "10px 12px" }}>
                    <div style={{ fontSize: 11, color: "var(--text-muted)" }}>路由评分</div>
                    <div
                      className="font-mono"
                      style={{ fontSize: 17, fontWeight: 700, color: "#38bdf8" }}
                    >
                      {(selectedStat.routing_score * 100).toFixed(1)}
                    </div>
                  </div>
                  <div className="glass-subcard" style={{ padding: "10px 12px" }}>
                    <div style={{ fontSize: 11, color: "var(--text-muted)" }}>成功率</div>
                    <div
                      className="font-mono"
                      style={{ fontSize: 17, fontWeight: 700, color: "#34d399" }}
                    >
                      {(selectedStat.success_rate * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="glass-subcard" style={{ padding: "10px 12px" }}>
                    <div style={{ fontSize: 11, color: "var(--text-muted)" }}>平均延迟</div>
                    <div
                      className="font-mono"
                      style={{ fontSize: 17, fontWeight: 700, color: "#a5b4fc" }}
                    >
                      {selectedStat.avg_ms.toFixed(0)}ms
                    </div>
                  </div>
                  <div className="glass-subcard" style={{ padding: "10px 12px" }}>
                    <div style={{ fontSize: 11, color: "var(--text-muted)" }}>累计调用</div>
                    <div className="font-mono" style={{ fontSize: 17, fontWeight: 700 }}>
                      {selectedStat.total}
                    </div>
                  </div>
                </div>

                {selectedStat.workflow?.length > 0 && (
                  <div>
                    <div
                      style={{
                        fontSize: 11.5,
                        color: "var(--text-muted)",
                        marginBottom: 6,
                      }}
                    >
                      教学编排工作流
                    </div>
                    <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                      {selectedStat.workflow.map((step, idx) => (
                        <span key={step} className="badge badge-indigo">
                          {idx + 1}. {step}
                        </span>
                      ))}
                    </div>
                  </div>
                )}

                {selectedStat.tool_scope?.length > 0 && (
                  <div>
                    <div
                      style={{
                        fontSize: 11.5,
                        color: "var(--text-muted)",
                        marginBottom: 6,
                      }}
                    >
                      隔离工具白名单 (Tool Scope)
                    </div>
                    <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                      {selectedStat.tool_scope.map((tool) => (
                        <span key={tool} className="badge badge-cyan font-mono">
                          <Wrench size={11} />
                          {tool}
                        </span>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <div style={{ fontSize: 13, color: "var(--text-muted)" }}>
                暂无该节点的统计数据，请连接后端或开启右上角「离线 3D 演示」。
              </div>
            )}
          </div>
        </TiltCard3D>
      </div>

      {/* Right: Multi-Agent Education Conversation & Trace */}
      <div
        className="glass-panel"
        style={{
          padding: 18,
          display: "flex",
          flexDirection: "column",
          gap: 12,
          minHeight: 700,
          maxHeight: 860,
        }}
      >
        {/* Session Bar */}
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 10,
            flexWrap: "wrap",
            paddingBottom: 10,
            borderBottom: "1px solid rgba(148,163,184,0.14)",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <Sparkles size={18} color="#38bdf8" />
            <span className="font-display" style={{ fontSize: 16, fontWeight: 600 }}>
              多 Agent 协同辅导台
            </span>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <input
              className="input-glass font-mono"
              style={{ width: 124, padding: "6px 10px", fontSize: 12 }}
              value={userId}
              onChange={(e) => setUserId(e.target.value)}
              placeholder="student_01"
              title="学生 ID（关联 Redis 工作记忆/学情画像 + Milvus zhilu_episodic_memory 情景记忆）"
            />
            <span className="badge badge-indigo font-mono" title="当前会话 ID">
              {convId}
            </span>
            <button
              type="button"
              className="btn-ghost"
              style={{ padding: "6px 10px", fontSize: 12 }}
              onClick={() => {
                setConvId(createConvId());
                setLastMeta(null);
                setInspectedTrace(null);
                setMessages([
                  {
                    id: "reset",
                    role: "assistant",
                    content: "已开启新学习会话，工作记忆上下文已重置（学情画像仍按学生 ID 持续演进）。",
                  },
                ]);
              }}
            >
              <RefreshCw size={13} />
              新会话
            </button>
          </div>
        </div>

        {/* Three-Layer Memory Strip */}
        <div
          className="glass-subcard"
          style={{
            padding: "8px 12px",
            display: "flex",
            alignItems: "center",
            gap: 8,
            flexWrap: "wrap",
            fontSize: 11.5,
            color: "var(--text-secondary)",
          }}
        >
          <Brain size={14} color="#c084fc" />
          <span style={{ fontWeight: 600, color: "var(--text-primary)" }}>三层学情记忆</span>
          <span className="badge badge-cyan font-mono">Redis 工作记忆 + 摘要</span>
          <span className="badge badge-violet font-mono">Milvus 情景记忆 (Partition: user_id)</span>
          <span className="badge badge-emerald font-mono">学情画像 (asyncio.Lock)</span>
        </div>

        {/* Sample Education Prompts */}
        <div style={{ display: "flex", gap: 7, flexWrap: "wrap" }}>
          {SAMPLE_PROMPTS.map((q) => (
            <button
              key={q}
              type="button"
              className="btn-ghost"
              style={{
                padding: "5px 10px",
                fontSize: 11.5,
                whiteSpace: "normal",
                textAlign: "left",
                lineHeight: 1.35,
              }}
              onClick={() => sendMessage(q)}
              disabled={sending}
            >
              {q}
            </button>
          ))}
        </div>

        {/* Messages Stream */}
        <div
          style={{
            flex: 1,
            overflowY: "auto",
            display: "flex",
            flexDirection: "column",
            gap: 12,
            paddingRight: 4,
          }}
        >
          {messages.map((m) => (
            <div
              key={m.id}
              style={{
                display: "flex",
                flexDirection: "column",
                alignItems: m.role === "user" ? "flex-end" : "flex-start",
                gap: 6,
              }}
            >
              <div
                style={{
                  maxWidth: "90%",
                  padding: "12px 15px",
                  borderRadius: 16,
                  background:
                    m.role === "user"
                      ? "linear-gradient(135deg, rgba(14,165,233,0.34), rgba(99,102,241,0.36))"
                      : "rgba(13, 21, 45, 0.85)",
                  border:
                    m.role === "user"
                      ? "1px solid rgba(56,189,248,0.45)"
                      : m.error
                      ? "1px solid rgba(251,113,133,0.45)"
                      : "1px solid rgba(148,163,184,0.18)",
                  boxShadow: "0 8px 24px rgba(2,6,23,0.35)",
                }}
              >
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: 6,
                    fontSize: 11.5,
                    color: "var(--text-secondary)",
                    marginBottom: 6,
                    flexWrap: "wrap",
                  }}
                >
                  {m.role === "user" ? (
                    <User size={13} />
                  ) : (
                    <Bot size={13} color="#38bdf8" />
                  )}
                  <span>
                    {m.role === "user" ? userId : "知路 ZhiLu Orchestrator"}
                  </span>
                  {m.meta && (
                    <>
                      <span className="badge badge-cyan">
                        {AGENT_LABEL_MAP[m.meta.primary_agent] || m.meta.primary_agent}
                      </span>
                      {m.meta.supporting_agents.map((sa) => (
                        <span key={sa} className="badge badge-indigo">
                          + {AGENT_LABEL_MAP[sa] || sa}
                        </span>
                      ))}
                      {m.meta.escalated && (
                        <span className="badge badge-rose">
                          <ShieldAlert size={11} />
                          已转接班主任
                        </span>
                      )}
                      <span
                        className="font-mono"
                        style={{ marginLeft: "auto", fontSize: 11 }}
                      >
                        {m.meta.latency_ms}ms
                      </span>
                    </>
                  )}
                </div>

                <div
                  style={{
                    whiteSpace: "pre-wrap",
                    fontSize: 13.8,
                    lineHeight: 1.68,
                  }}
                >
                  {m.content}
                </div>

                {m.error && (
                  <div
                    className="font-mono"
                    style={{ marginTop: 8, fontSize: 11.5, color: "#fda4af" }}
                  >
                    错误详情：{m.error}
                  </div>
                )}

                {m.meta && (
                  <div
                    style={{
                      marginTop: 10,
                      paddingTop: 10,
                      borderTop: "1px dashed rgba(148,163,184,0.2)",
                      display: "flex",
                      flexDirection: "column",
                      gap: 8,
                    }}
                  >
                    <div
                      style={{
                        display: "flex",
                        gap: 6,
                        flexWrap: "wrap",
                        alignItems: "center",
                      }}
                    >
                      <span className="badge badge-violet font-mono">
                        意图: {m.meta.intent} ({(m.meta.intent_confidence * 100).toFixed(0)}%)
                      </span>
                      {m.meta.knowledge_used && (
                        <span className="badge badge-emerald">
                          <Database size={11} />
                          Milvus RAG 命中
                          {m.meta.knowledge_layer ? ` · ${m.meta.knowledge_layer}` : ""}
                        </span>
                      )}
                      {m.meta.knowledge_layer && (
                        <span
                          className="badge badge-indigo"
                          title="意图门控自动映射优先知识层"
                        >
                          <Layers size={10} />
                          {LAYER_LABELS[m.meta.knowledge_layer] || m.meta.knowledge_layer}
                        </span>
                      )}
                      {m.meta.tools_used.map((t) => (
                        <span key={t} className="badge badge-cyan font-mono">
                          <Wrench size={10} />
                          {t}
                        </span>
                      ))}
                      {!demoMode && m.meta.request_id && (
                        <button
                          type="button"
                          className="btn-ghost"
                          style={{
                            padding: "3px 8px",
                            fontSize: 11,
                            marginLeft: "auto",
                          }}
                          onClick={() => handleLoadTrace(m.meta!.request_id)}
                          disabled={traceLoading}
                        >
                          <Activity size={11} />
                          查看工具轨迹
                        </button>
                      )}
                    </div>

                    {m.meta.routing_reason && (
                      <div style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
                        路由依据：{m.meta.routing_reason}
                        {m.meta.routing_confidence > 0 && (
                          <span className="font-mono" style={{ marginLeft: 8, color: "#7dd3fc" }}>
                            置信度 {(m.meta.routing_confidence * 100).toFixed(0)}%
                          </span>
                        )}
                      </div>
                    )}

                    {/* 3-way intent source scores */}
                    {Object.keys(m.meta.intent_source_scores || {}).length > 0 && (
                      <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
                        {Object.entries(m.meta.intent_source_scores).map(
                          ([src, score]) => (
                            <div key={src} style={{ minWidth: 115, flex: 1 }}>
                              <div
                                style={{
                                  display: "flex",
                                  justifyContent: "space-between",
                                  fontSize: 10.5,
                                  color: "var(--text-muted)",
                                }}
                              >
                                <span>{SOURCE_LABELS[src] || src}</span>
                                <span className="font-mono">
                                  {(score * 100).toFixed(0)}%
                                </span>
                              </div>
                              <div
                                style={{
                                  height: 4,
                                  borderRadius: 99,
                                  background: "rgba(148,163,184,0.18)",
                                  overflow: "hidden",
                                  marginTop: 3,
                                }}
                              >
                                <div
                                  style={{
                                    width: `${Math.min(100, Math.max(4, score * 100))}%`,
                                    height: "100%",
                                    background:
                                      "linear-gradient(90deg, #38bdf8, #818cf8)",
                                  }}
                                />
                              </div>
                            </div>
                          )
                        )}
                      </div>
                    )}

                    {/* Structured Education Entities */}
                    {Object.keys(m.meta.entities || {}).length > 0 && (
                      <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                        {Object.entries(m.meta.entities).map(([k, vals]) => (
                          <span key={k} className="badge badge-amber font-mono">
                            {ENTITY_LABELS[k] || k}: {vals.join(", ")}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          ))}
        </div>

        {/* Inline Tool Trace Drawer if inspected */}
        {inspectedTrace && (
          <div
            className="glass-subcard"
            style={{
              padding: "10px 12px",
              borderColor: "rgba(56,189,248,0.4)",
              fontSize: 12,
            }}
          >
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                marginBottom: 6,
              }}
            >
              <span className="font-mono" style={{ color: "#7dd3fc" }}>
                Trace · {inspectedTrace.request_id} ({inspectedTrace.latency_ms}ms)
              </span>
              <button
                type="button"
                className="btn-ghost"
                style={{ padding: "2px 8px", fontSize: 11 }}
                onClick={() => setInspectedTrace(null)}
              >
                收起
              </button>
            </div>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              {inspectedTrace.tool_calls.length === 0 ? (
                <span style={{ color: "var(--text-muted)" }}>
                  本次请求未触发外部工具调用
                </span>
              ) : (
                inspectedTrace.tool_calls.map((tc, idx) => (
                  <span
                    key={`${tc.tool_name}-${idx}`}
                    className="badge badge-cyan font-mono"
                  >
                    {tc.tool_name || "tool"}
                    {tc.agent ? ` (${tc.agent})` : ""} · {tc.latency_ms ?? 0}ms
                    {tc.cached ? " [CACHE]" : ""}
                    {tc.reranked ? " [RERANK]" : ""}
                  </span>
                ))
              )}
            </div>
          </div>
        )}

        {/* Composer */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            sendMessage();
          }}
          style={{ display: "flex", gap: 10 }}
        >
          <input
            className="input-glass"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="输入学习问题，例如：请讲一下高数导数几何意义，并帮我制定两周每天 2 小时的提分计划"
            disabled={sending}
          />
          <button
            type="submit"
            className="btn-primary"
            disabled={sending || !input.trim()}
          >
            <Send size={15} />
            {sending ? "协同路由中..." : "发送"}
          </button>
        </form>
      </div>
    </div>
  );
}
