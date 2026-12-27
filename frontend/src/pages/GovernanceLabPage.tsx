import { useEffect, useId, useRef, useState } from "react";
import DOMPurify from "dompurify";
import {
  AlertTriangle,
  BookMarked,
  CheckCircle2,
  Code2,
  GitBranch,
  RefreshCw,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import { echoMindApi } from "../api/client";
import {
  MOCK_BAD_CASES,
  MOCK_GRAPH_MERMAID,
  MOCK_REFLECTIONS,
} from "../api/mockData";
import { TiltCard3D } from "../components/TiltCard3D";
import type {
  BadCaseListResponse,
  BadCaseRecord,
  GraphMermaidResponse,
  ReflectionsListResponse,
} from "../types/echomind";

interface GovernanceLabPageProps {
  apiBase: string;
  demoMode: boolean;
}

const AGENT_FILTER_OPTIONS = [
  { key: "all", label: "全部 Agent" },
  { key: "knowledge_qa", label: "knowledge_qa" },
  { key: "homework_tutor", label: "homework_tutor" },
  { key: "study_plan", label: "study_plan" },
  { key: "exam_consult", label: "exam_consult" },
  { key: "course_recommend", label: "course_recommend" },
  { key: "general", label: "general" },
];

let _mermaidInitialized = false;

export function GovernanceLabPage({
  apiBase,
  demoMode,
}: GovernanceLabPageProps) {
  const [graphData, setGraphData] = useState<GraphMermaidResponse | null>(
    demoMode ? MOCK_GRAPH_MERMAID : null
  );
  const [showRawMermaid, setShowRawMermaid] = useState(false);
  const [renderedSvg, setRenderedSvg] = useState<string>("");
  const [mermaidErr, setMermaidErr] = useState<string | null>(null);
  const mermaidRenderId = useId().replace(/:/g, "");

  const [badCases, setBadCases] = useState<BadCaseListResponse | null>(
    demoMode ? MOCK_BAD_CASES : null
  );
  const [priorityFilter, setPriorityFilter] = useState<string>("all");
  const [statusFilter, setStatusFilter] = useState<string>("all");
  const [selectedCase, setSelectedCase] = useState<BadCaseRecord | null>(null);

  // 审核表单状态
  const [verifyStatus, setVerifyStatus] = useState<"verified" | "fixed" | "dismissed">("verified");
  const [verifyLesson, setVerifyLesson] = useState("");
  const [verifyExpectedIntent, setVerifyExpectedIntent] = useState("");
  const [verifySubject, setVerifySubject] = useState("通用");
  const [verifyNote, setVerifyNote] = useState("");
  const [promoteLesson, setPromoteLesson] = useState(true);
  const [verifying, setVerifying] = useState(false);
  const [verifyMsg, setVerifyMsg] = useState<string | null>(null);

  const [reflections, setReflections] = useState<ReflectionsListResponse | null>(
    demoMode ? MOCK_REFLECTIONS : null
  );
  const [reflectionAgentFilter, setReflectionAgentFilter] = useState<string>("all");

  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const renderCounterRef = useRef(0);

  const loadGraph = async (signal?: AbortSignal) => {
    if (demoMode) {
      setGraphData(MOCK_GRAPH_MERMAID);
      return;
    }
    try {
      const gRes = await echoMindApi.getGraphMermaid(apiBase, signal);
      if (!signal?.aborted) setGraphData(gRes);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") return;
      setErrorMsg(err instanceof Error ? err.message : "加载 LangGraph 拓扑失败");
    }
  };

  const loadBadCases = async (signal?: AbortSignal) => {
    if (demoMode) {
      const filteredCases = MOCK_BAD_CASES.items.filter((item) => {
        if (priorityFilter !== "all" && item.priority !== priorityFilter) return false;
        if (statusFilter !== "all" && item.status !== statusFilter) return false;
        return true;
      });
      setBadCases({ ...MOCK_BAD_CASES, items: filteredCases });
      return;
    }
    try {
      const bRes = await echoMindApi.listBadCases(
        apiBase,
        { priority: priorityFilter, status: statusFilter, limit: 50 },
        signal
      );
      if (!signal?.aborted) setBadCases(bRes);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") return;
      setErrorMsg(err instanceof Error ? err.message : "加载 Bad Case 失败");
    }
  };

  const loadReflections = async (signal?: AbortSignal) => {
    if (demoMode) {
      const filteredRefs = MOCK_REFLECTIONS.items.filter(
        (r) => reflectionAgentFilter === "all" || r.agent_type === reflectionAgentFilter
      );
      setReflections({ ...MOCK_REFLECTIONS, items: filteredRefs });
      return;
    }
    try {
      const rRes = await echoMindApi.listReflections(apiBase, reflectionAgentFilter, 50, signal);
      if (!signal?.aborted) setReflections(rRes);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") return;
      setErrorMsg(err instanceof Error ? err.message : "加载反思经验库失败");
    }
  };

  const loadAll = async (signal?: AbortSignal) => {
    setErrorMsg(null);
    if (demoMode) {
      await Promise.all([loadGraph(), loadBadCases(), loadReflections()]);
      return;
    }
    setLoading(true);
    try {
      await Promise.all([
        loadGraph(signal),
        loadBadCases(signal),
        loadReflections(signal),
      ]);
    } finally {
      if (!signal?.aborted) setLoading(false);
    }
  };

  // 拆分按需拉取，避免切换 Bad Case 或反思筛选时重复拉取 /graph/mermaid
  useEffect(() => {
    const controller = new AbortController();
    setErrorMsg(null);
    loadGraph(controller.signal);
    return () => controller.abort();
  }, [apiBase, demoMode]);

  useEffect(() => {
    const controller = new AbortController();
    loadBadCases(controller.signal);
    return () => controller.abort();
  }, [apiBase, demoMode, priorityFilter, statusFilter]);

  useEffect(() => {
    const controller = new AbortController();
    loadReflections(controller.signal);
    return () => controller.abort();
  }, [apiBase, demoMode, reflectionAgentFilter]);

  // 使用开源库 mermaid + DOMPurify 双重安全渲染 LangGraph 状态图 SVG
  useEffect(() => {
    let cancelled = false;
    const dsl = graphData?.mermaid?.trim();
    if (!dsl) {
      setRenderedSvg("");
      return;
    }

    (async () => {
      try {
        const mermaidMod = await import("mermaid");
        const mermaid = mermaidMod.default;
        if (!_mermaidInitialized) {
          mermaid.initialize({
            startOnLoad: false,
            theme: "dark",
            securityLevel: "strict",
            themeVariables: {
              primaryColor: "#132247",
              primaryTextColor: "#eef4ff",
              primaryBorderColor: "#38bdf8",
              lineColor: "#7dd3fc",
              secondaryColor: "#1e1b4b",
              tertiaryColor: "#0f172a",
              fontFamily: "system-ui, -apple-system, sans-serif",
            },
          });
          _mermaidInitialized = true;
        }
        renderCounterRef.current += 1;
        const uniqueId = `zhilu-graph-${mermaidRenderId}-${renderCounterRef.current}`;
        const { svg } = await mermaid.render(uniqueId, dsl);
        const sanitizedSvg = DOMPurify.sanitize(svg, {
          USE_PROFILES: { svg: true, svgFilters: true },
        });
        if (!cancelled) {
          setRenderedSvg(sanitizedSvg);
          setMermaidErr(null);
        }
      } catch (err) {
        if (!cancelled) {
          setMermaidErr(err instanceof Error ? err.message : "Mermaid SVG 渲染失败");
          setRenderedSvg("");
        }
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [graphData?.mermaid, mermaidRenderId]);

  const openVerifyPanel = (rec: BadCaseRecord) => {
    setSelectedCase(rec);
    setVerifyStatus(rec.status === "fixed" ? "fixed" : "verified");
    setVerifyLesson(rec.lesson || rec.fix_instruction || "");
    setVerifyExpectedIntent(rec.expected_intent || "");
    setVerifySubject("通用");
    setVerifyNote(rec.reviewer_note || "");
    setPromoteLesson(true);
    setVerifyMsg(null);
  };

  const handleVerifySubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedCase) return;
    setVerifying(true);
    setVerifyMsg(null);

    try {
      if (demoMode) {
        const updatedRecord: BadCaseRecord = {
          ...selectedCase,
          status: verifyStatus,
          lesson: verifyLesson,
          expected_intent: verifyExpectedIntent || selectedCase.expected_intent,
          reviewer_note: verifyNote,
        };
        setBadCases((prev) =>
          prev
            ? {
                ...prev,
                items: prev.items.map((x) =>
                  x.case_id === selectedCase.case_id ? updatedRecord : x
                ),
              }
            : prev
        );
        if (promoteLesson && verifyLesson.trim() && verifyStatus !== "dismissed") {
          setReflections((prev) =>
            prev
              ? {
                  ...prev,
                  backend: {
                    ...prev.backend,
                    count: (prev.backend.count ?? prev.items.length) + 1,
                  },
                  items: [
                    {
                      lesson_id: `demo-promoted-${Date.now()}`,
                      agent_type: selectedCase.primary_agent || "general",
                      subject: verifySubject || "通用",
                      query_pattern: selectedCase.message,
                      failure_reason: selectedCase.failure_reason,
                      lesson: verifyLesson.trim(),
                      verified: true,
                      hit_count: 1,
                      created_at: new Date().toISOString(),
                    },
                    ...prev.items,
                  ],
                }
              : prev
          );
        }
        setSelectedCase(updatedRecord);
        setVerifyMsg("演示模式：审核状态已更新，避坑教训已模拟晋升入 Milvus 反思经验库");
        return;
      }

      const res = await echoMindApi.verifyBadCase(apiBase, selectedCase.case_id, {
        status: verifyStatus,
        expected_intent: verifyExpectedIntent.trim() || null,
        lesson: verifyLesson.trim() || null,
        promote_lesson: promoteLesson,
        reviewer_note: verifyNote.trim(),
        subject: verifySubject.trim() || "通用",
      });
      // 兼容返回完整 record 或精简响应，避免审核提交后展开面板被 undefined 折叠
      setSelectedCase(
        res.record ?? {
          ...selectedCase,
          status: res.status,
          lesson: res.lesson ?? verifyLesson.trim() ?? selectedCase.lesson,
          expected_intent: verifyExpectedIntent.trim() || selectedCase.expected_intent,
          reviewer_note: verifyNote.trim() || selectedCase.reviewer_note,
        }
      );
      setVerifyMsg(
        `审核完成 (${res.status})${
          res.promoted_lesson_id ? ` · 教训已晋升入反思库 (${res.promoted_lesson_id})` : ""
        }${res.learned_intent ? " · 已同步在线纠正意图模板" : ""}`
      );
      await Promise.all([loadBadCases(), loadReflections()]);
    } catch (err) {
      setVerifyMsg(err instanceof Error ? `审核失败：${err.message}` : "审核失败");
    } finally {
      setVerifying(false);
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          gap: 12,
          flexWrap: "wrap",
        }}
      >
        <div>
          <h2 className="font-display" style={{ margin: 0, fontSize: 19 }}>
            LangGraph 状态图拓扑、Bad Case 审核与 Reflexion 反思经验库
          </h2>
          <div style={{ fontSize: 12.5, color: "var(--text-secondary)", marginTop: 3 }}>
            GET /graph/mermaid · GET /bad-cases · POST /bad-cases/&#123;case_id&#125;/verify · GET /reflections
          </div>
        </div>
        <button
          type="button"
          className="btn-ghost"
          onClick={() => loadAll()}
          disabled={loading}
        >
          <RefreshCw size={14} className={loading ? "spin-slow" : ""} />
          刷新治理数据
        </button>
      </div>

      {errorMsg && (
        <div
          className="glass-panel"
          style={{
            padding: "10px 16px",
            borderColor: "rgba(251,113,133,0.45)",
            color: "#fda4af",
            fontSize: 13,
          }}
        >
          {errorMsg}（可开启右上角「离线 3D 演示」预览完整拓扑与治理工作台）
        </div>
      )}

      {/* 1. LangGraph Mermaid Topology Panel */}
      <div className="glass-panel" style={{ padding: 20, display: "flex", flexDirection: "column", gap: 14 }}>
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: 10,
            flexWrap: "wrap",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <GitBranch size={18} color="#38bdf8" />
            <h3 className="font-display" style={{ margin: 0, fontSize: 16 }}>
              LangGraph 实时编译态拓扑图 (Mermaid SVG)
            </h3>
            <span className="badge badge-cyan font-mono">
              engine: {graphData?.engine || "langgraph"}
            </span>
            <span className="badge badge-indigo font-mono">
              {graphData?.nodes?.length ?? 0} 个节点
            </span>
          </div>

          <button
            type="button"
            className="btn-ghost"
            style={{ fontSize: 12, padding: "5px 10px" }}
            onClick={() => setShowRawMermaid((v) => !v)}
          >
            <Code2 size={13} />
            {showRawMermaid ? "查看 SVG 拓扑图" : "查看 Mermaid 源码"}
          </button>
        </div>

        {/* Node Badges */}
        {graphData?.nodes && graphData.nodes.length > 0 && (
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
            {graphData.nodes
              .filter((n) => n !== "__start__" && n !== "__end__")
              .map((node) => (
                <span
                  key={node}
                  className={`badge font-mono ${
                    node === "input_guard"
                      ? "badge-rose"
                      : node === "task_decompose" || node === "wave_gate"
                      ? "badge-amber"
                      : node === "quality_gate" || node === "reflect" || node === "reflection_recall"
                      ? "badge-violet"
                      : node.startsWith("agent_")
                      ? "badge-emerald"
                      : "badge-cyan"
                  }`}
                >
                  {node}
                </span>
              ))}
          </div>
        )}

        {showRawMermaid || mermaidErr ? (
          <div>
            {mermaidErr && (
              <div style={{ fontSize: 12, color: "#fda4af", marginBottom: 8 }}>
                SVG 渲染回退为源码视图：{mermaidErr}
              </div>
            )}
            <pre
              className="glass-subcard font-mono"
              style={{
                padding: 14,
                fontSize: 12,
                overflowX: "auto",
                color: "#cbd5e1",
                margin: 0,
                lineHeight: 1.55,
              }}
            >
              {graphData?.mermaid || "暂无拓扑数据"}
            </pre>
          </div>
        ) : (
          <div
            className="glass-subcard"
            style={{
              padding: 16,
              overflowX: "auto",
              minHeight: 220,
              display: "flex",
              justifyContent: "center",
              alignItems: "center",
              background: "rgba(9, 14, 34, 0.72)",
            }}
          >
            {renderedSvg ? (
              <div
                style={{ width: "100%", display: "flex", justifyContent: "center" }}
                dangerouslySetInnerHTML={{ __html: renderedSvg }}
              />
            ) : (
              <span style={{ fontSize: 13, color: "var(--text-muted)" }}>
                正在渲染 LangGraph Mermaid 流程图...
              </span>
            )}
          </div>
        )}
      </div>

      {/* 2. Bad Case Review Workbench */}
      <div className="glass-panel" style={{ padding: 20, display: "flex", flexDirection: "column", gap: 14 }}>
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: 10,
            flexWrap: "wrap",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <ShieldAlert size={18} color="#fb7185" />
            <h3 className="font-display" style={{ margin: 0, fontSize: 16 }}>
              Bad Case 采集池与教研审核工作台
            </h3>
            <span className="badge badge-rose font-mono">
              P0: {badCases?.stats?.by_priority?.P0 ?? 0}
            </span>
            <span className="badge badge-amber font-mono">
              P1: {badCases?.stats?.by_priority?.P1 ?? 0}
            </span>
            <span className="badge badge-indigo font-mono">
              总计: {badCases?.stats?.unique_cases ?? badCases?.stats?.total ?? badCases?.items?.length ?? 0}
            </span>
          </div>

          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <select
              className="input-glass font-mono"
              style={{ width: 120, padding: "5px 8px", fontSize: 12 }}
              value={priorityFilter}
              onChange={(e) => setPriorityFilter(e.target.value)}
            >
              <option value="all">全部优先级</option>
              <option value="P0">仅 P0</option>
              <option value="P1">仅 P1</option>
              <option value="P2">仅 P2</option>
            </select>
            <select
              className="input-glass font-mono"
              style={{ width: 130, padding: "5px 8px", fontSize: 12 }}
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
            >
              <option value="all">全部状态</option>
              <option value="pending">待审核 pending</option>
              <option value="verified">已确认 verified</option>
              <option value="fixed">已修复 fixed</option>
              <option value="dismissed">已忽略 dismissed</option>
            </select>
          </div>
        </div>

        {(badCases?.items || []).length === 0 ? (
          <div style={{ fontSize: 13, color: "var(--text-muted)" }}>
            当前筛选条件下暂无 Bad Case。在「3D 辅导中枢」对 AI 回复点踩，或触发 Reflexion 重试后会自动沉淀到此处。
          </div>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            {(badCases?.items || []).map((rec) => {
              const isSelected = selectedCase?.case_id === rec.case_id;
              return (
                <div
                  key={rec.case_id}
                  className="glass-subcard"
                  style={{
                    padding: "12px 14px",
                    borderColor: isSelected ? "rgba(56,189,248,0.65)" : undefined,
                  }}
                >
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      gap: 10,
                      flexWrap: "wrap",
                    }}
                  >
                    <div style={{ display: "flex", alignItems: "center", gap: 7, flexWrap: "wrap" }}>
                      <span
                        className={`badge font-mono ${
                          rec.priority === "P0"
                            ? "badge-rose"
                            : rec.priority === "P1"
                            ? "badge-amber"
                            : "badge-cyan"
                        }`}
                      >
                        {rec.priority}
                      </span>
                      <span className="badge badge-violet font-mono">{rec.failure_reason}</span>
                      <span className="badge badge-indigo font-mono">
                        {rec.primary_agent || "general"}
                      </span>
                      <span
                        className={`badge font-mono ${
                          rec.status === "verified" || rec.status === "fixed"
                            ? "badge-emerald"
                            : "badge-amber"
                        }`}
                      >
                        {rec.status}
                      </span>
                      <span className="font-mono" style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                        频次 ×{rec.frequency} · {rec.trigger_source}
                      </span>
                    </div>

                    <button
                      type="button"
                      className="btn-ghost"
                      style={{ padding: "4px 10px", fontSize: 11.5 }}
                      onClick={() =>
                        isSelected ? setSelectedCase(null) : openVerifyPanel(rec)
                      }
                    >
                      {isSelected ? "收起审核" : "展开审核 / 晋升教训"}
                    </button>
                  </div>

                  <div style={{ marginTop: 8, fontSize: 13, color: "#eef4ff" }}>
                    <strong>学生提问：</strong>
                    {rec.message}
                  </div>
                  {rec.lesson && (
                    <div style={{ marginTop: 4, fontSize: 12, color: "#7dd3fc" }}>
                      候选避坑教训：{rec.lesson}
                    </div>
                  )}

                  {isSelected && (
                    <form
                      onSubmit={handleVerifySubmit}
                      style={{
                        marginTop: 12,
                        paddingTop: 12,
                        borderTop: "1px dashed rgba(148,163,184,0.22)",
                        display: "flex",
                        flexDirection: "column",
                        gap: 10,
                      }}
                    >
                      <div className="cards-grid-2">
                        <div className="glass-subcard" style={{ padding: 10 }}>
                          <div style={{ fontSize: 11, color: "#fda4af", marginBottom: 4 }}>
                            首轮问题初稿 (first_draft)
                          </div>
                          <div style={{ fontSize: 12, color: "var(--text-secondary)", whiteSpace: "pre-wrap" }}>
                            {rec.first_draft_response || "（无初稿记录）"}
                          </div>
                        </div>
                        <div className="glass-subcard" style={{ padding: 10 }}>
                          <div style={{ fontSize: 11, color: "#6ee7b7", marginBottom: 4 }}>
                            改写后最终回复 (final_response)
                          </div>
                          <div style={{ fontSize: 12, color: "var(--text-secondary)", whiteSpace: "pre-wrap" }}>
                            {rec.final_response || "（等待人工处理）"}
                          </div>
                        </div>
                      </div>

                      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: 10 }}>
                        <div>
                          <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>
                            审核结论
                          </div>
                          <select
                            className="input-glass"
                            style={{ padding: "6px 8px", fontSize: 12 }}
                            value={verifyStatus}
                            onChange={(e) =>
                              setVerifyStatus(e.target.value as "verified" | "fixed" | "dismissed")
                            }
                          >
                            <option value="verified">verified（确认有效）</option>
                            <option value="fixed">fixed（已修复归档）</option>
                            <option value="dismissed">dismissed（误报忽略）</option>
                          </select>
                        </div>
                        <div>
                          <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>
                            学科标签（入 Milvus 反思库）
                          </div>
                          <input
                            className="input-glass"
                            style={{ padding: "6px 8px", fontSize: 12 }}
                            value={verifySubject}
                            onChange={(e) => setVerifySubject(e.target.value)}
                            placeholder="高等数学 / 通用"
                          />
                        </div>
                        <div>
                          <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>
                            可选：纠正期望意图 (expected_intent)
                          </div>
                          <input
                            className="input-glass font-mono"
                            style={{ padding: "6px 8px", fontSize: 12 }}
                            value={verifyExpectedIntent}
                            onChange={(e) => setVerifyExpectedIntent(e.target.value)}
                            placeholder="如 concept_explain"
                          />
                        </div>
                      </div>

                      <div>
                        <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 4 }}>
                          审核后晋升的跨会话避坑教训 (lesson)
                        </div>
                        <textarea
                          className="input-glass"
                          rows={2}
                          style={{ fontSize: 12.5, resize: "vertical" }}
                          value={verifyLesson}
                          onChange={(e) => setVerifyLesson(e.target.value)}
                          placeholder="提炼不含具体题号和个人隐私的通用教学避坑规则..."
                        />
                      </div>

                      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10, flexWrap: "wrap" }}>
                        <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, cursor: "pointer" }}>
                          <input
                            type="checkbox"
                            checked={promoteLesson}
                            onChange={(e) => setPromoteLesson(e.target.checked)}
                          />
                          同步晋升该教训写入 Milvus 反思经验库（verified=True）
                        </label>

                        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                          <input
                            className="input-glass"
                            style={{ width: 200, padding: "6px 8px", fontSize: 12 }}
                            value={verifyNote}
                            onChange={(e) => setVerifyNote(e.target.value)}
                            placeholder="教研审核备注（可选）"
                          />
                          <button type="submit" className="btn-primary" disabled={verifying}>
                            <CheckCircle2 size={14} />
                            {verifying ? "提交中..." : "提交审核"}
                          </button>
                        </div>
                      </div>

                      {verifyMsg && (
                        <div style={{ fontSize: 12, color: "#6ee7b7" }}>{verifyMsg}</div>
                      )}
                    </form>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* 3. Milvus Reflection Memory Store */}
      <div className="glass-panel" style={{ padding: 20, display: "flex", flexDirection: "column", gap: 14 }}>
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: 10,
            flexWrap: "wrap",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <BookMarked size={18} color="#c084fc" />
            <h3 className="font-display" style={{ margin: 0, fontSize: 16 }}>
              Milvus 跨会话 Reflexion 反思经验库
            </h3>
            <span className="badge badge-violet font-mono">
              {reflections?.backend?.backend || "milvus"} · {reflections?.backend?.collection || "zhilu_reflection_memory"}
            </span>
            <span className="badge badge-emerald font-mono">
              已验证教训 {reflections?.backend?.count ?? reflections?.items?.length ?? 0} 条
            </span>
          </div>

          <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
            {AGENT_FILTER_OPTIONS.map((opt) => (
              <button
                key={opt.key}
                type="button"
                className="btn-ghost"
                style={{
                  padding: "4px 9px",
                  fontSize: 11.5,
                  borderColor:
                    reflectionAgentFilter === opt.key ? "rgba(192,132,252,0.75)" : undefined,
                  background:
                    reflectionAgentFilter === opt.key ? "rgba(192,132,252,0.16)" : undefined,
                }}
                onClick={() => setReflectionAgentFilter(opt.key)}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        {(reflections?.items || []).length === 0 ? (
          <div style={{ fontSize: 13, color: "var(--text-muted)" }}>
            当前 Agent 分区下暂无已验证反思教训。
          </div>
        ) : (
          <div className="cards-grid-3">
            {(reflections?.items || []).map((item, idx) => (
              <TiltCard3D key={item.lesson_id || item.id || `${item.agent_type}-${idx}`}>
                <div style={{ padding: 15, display: "flex", flexDirection: "column", gap: 8, height: "100%" }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                    <span className="badge badge-cyan font-mono">{item.agent_type}</span>
                    <span className="badge badge-amber">{item.subject}</span>
                    <span className="badge badge-emerald font-mono">命中 ×{item.hit_count}</span>
                  </div>
                  <div style={{ fontSize: 12, color: "var(--text-muted)" }}>
                    触发模式：{item.query_pattern}
                  </div>
                  <div style={{ fontSize: 13, color: "#eef4ff", lineHeight: 1.55 }}>
                    <Sparkles size={12} color="#c084fc" style={{ marginRight: 5, verticalAlign: "middle" }} />
                    {item.lesson}
                  </div>
                  <div className="font-mono" style={{ fontSize: 11, color: "var(--text-muted)", marginTop: "auto", display: "flex", justifyContent: "space-between" }}>
                    <span>reason: {item.failure_reason}</span>
                    <span style={{ color: item.verified ? "#34d399" : "#fda4af" }}>
                      {item.verified ? "verified" : "unverified"}
                    </span>
                  </div>
                </div>
              </TiltCard3D>
            ))}
          </div>
        )}
      </div>

      {/* Info Footer */}
      <div className="glass-subcard" style={{ padding: "10px 14px", fontSize: 12, color: "var(--text-secondary)", display: "flex", alignItems: "center", gap: 8 }}>
        <AlertTriangle size={14} color="#fbbf24" />
        <span>
          防自我污染护栏：仅重试验证通过或在此审核确认的教训（verified=True）才会写入 Milvus 反思库，并在答前以相似度 ≥ 0.78 精准召回 Top-2 注入对应 Agent。
        </span>
      </div>
    </div>
  );
}
