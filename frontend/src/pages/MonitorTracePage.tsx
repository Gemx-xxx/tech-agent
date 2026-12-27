import { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Gauge,
  RefreshCw,
  Search,
  ShieldCheck,
  Wrench,
} from "lucide-react";
import { echoMindApi } from "../api/client";
import { MOCK_METRICS, MOCK_MONITOR, MOCK_TRACES } from "../api/mockData";
import { TiltCard3D } from "../components/TiltCard3D";
import type { MonitorResponse, ToolTraceRecord } from "../types/echomind";

interface MonitorTracePageProps {
  apiBase: string;
  demoMode: boolean;
  demoTraces: ToolTraceRecord[];
}

const AGENT_CN_NAMES: Record<string, string> = {
  general: "通用学习导诊",
  knowledge_qa: "知识点答疑",
  homework_tutor: "苏格拉底作业辅导",
  study_plan: "学习计划规划",
  exam_consult: "考纲与备考咨询",
  course_recommend: "课程路径推荐",
  escalation: "人工班主任升级",
};

function agentTitle(key: string): string {
  const base = key.replace(/_\d+$/, "");
  return AGENT_CN_NAMES[base] || key;
}

export function MonitorTracePage({
  apiBase,
  demoMode,
  demoTraces,
}: MonitorTracePageProps) {
  const [monitor, setMonitor] = useState<MonitorResponse | null>(
    demoMode ? MOCK_MONITOR : null
  );
  const [traces, setTraces] = useState<ToolTraceRecord[]>(
    demoMode ? [...demoTraces, ...MOCK_TRACES] : []
  );
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedTrace, setSelectedTrace] = useState<ToolTraceRecord | null>(
    demoMode ? MOCK_TRACES[0] : null
  );
  const [lookupId, setLookupId] = useState("");
  const [lookupMsg, setLookupMsg] = useState<string | null>(null);
  const [metricsText, setMetricsText] = useState<string | null>(null);
  const [metricsLoading, setMetricsLoading] = useState(false);

  const handleLoadMetrics = async () => {
    if (metricsText !== null) {
      setMetricsText(null);
      return;
    }
    if (demoMode) {
      setMetricsText(MOCK_METRICS);
      return;
    }
    setMetricsLoading(true);
    try {
      const txt = await echoMindApi.getMetricsText(apiBase);
      setMetricsText(txt);
    } catch (err) {
      setMetricsText(
        `获取 /metrics 失败: ${err instanceof Error ? err.message : String(err)}`
      );
    } finally {
      setMetricsLoading(false);
    }
  };

  const loadData = async (signal?: AbortSignal) => {
    if (demoMode) {
      setMonitor(MOCK_MONITOR);
      const merged = [...demoTraces, ...MOCK_TRACES];
      setTraces(merged);
      setSelectedTrace((prev) =>
        prev && merged.some((t) => t.request_id === prev.request_id)
          ? prev
          : merged[0] || null
      );
      setError(null);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const [mRes, tRes] = await Promise.all([
        echoMindApi.getMonitor(apiBase, signal),
        echoMindApi.getRecentToolTraces(apiBase, 20, signal),
      ]);
      if (signal?.aborted) return;
      const items = tRes.items || [];
      setMonitor(mRes);
      setTraces(items);
      setSelectedTrace((prev) =>
        prev && items.some((t) => t.request_id === prev.request_id)
          ? prev
          : items[0] || null
      );
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") return;
      setError(err instanceof Error ? err.message : "加载监控数据失败");
    } finally {
      if (!signal?.aborted) setLoading(false);
    }
  };

  useEffect(() => {
    const controller = new AbortController();
    loadData(controller.signal);
    return () => controller.abort();
  }, [apiBase, demoMode, demoTraces]);

  const handleLookupTrace = async (e: React.FormEvent) => {
    e.preventDefault();
    const id = lookupId.trim();
    if (!id) return;
    setLookupMsg(null);
    if (demoMode) {
      const hit = traces.find((t) => t.request_id.includes(id));
      if (hit) {
        setSelectedTrace(hit);
        setLookupMsg(`已定位轨迹 ${hit.request_id}`);
      } else {
        setLookupMsg(`演示记录中未找到 ${id}`);
      }
      return;
    }
    try {
      const res = await echoMindApi.getToolTrace(apiBase, id);
      if (res.found && "request_id" in res.trace) {
        const rec = res.trace as ToolTraceRecord;
        setSelectedTrace(rec);
        setTraces((prev) =>
          prev.some((x) => x.request_id === rec.request_id)
            ? prev
            : [rec, ...prev]
        );
        setLookupMsg(`已查询到请求轨迹 ${rec.request_id}`);
      } else {
        setLookupMsg(`未找到 request_id=${id} 对应的工具轨迹`);
      }
    } catch (err) {
      setLookupMsg(err instanceof Error ? err.message : "查询轨迹失败");
    }
  };

  const agentEntries = Object.entries(monitor?.agent_stats || {});
  const totalRequests = agentEntries.reduce((acc, [, s]) => acc + (s.total || 0), 0);
  const weightedSuccess =
    totalRequests > 0
      ? agentEntries.reduce(
          (acc, [, s]) => acc + (s.success_rate || 0) * (s.total || 0),
          0
        ) / totalRequests
      : 1;
  const weightedLatency =
    totalRequests > 0
      ? agentEntries.reduce(
          (acc, [, s]) => acc + (s.avg_ms || 0) * (s.total || 0),
          0
        ) / totalRequests
      : 0;
  const openCircuits = Object.values(monitor?.tool_stats || {}).filter(
    (t) => String(t.circuit_state || "CLOSED").toUpperCase() === "OPEN"
  ).length;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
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
            在线监控、动态降权与请求级工具轨迹
          </h2>
          <div style={{ fontSize: 12.5, color: "var(--text-secondary)", marginTop: 3 }}>
            GET /monitor · GET /metrics (Prometheus) · GET /trace/tools · Z-score 异常检测与三态熔断器
          </div>
        </div>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <button
            type="button"
            className="btn-ghost"
            onClick={handleLoadMetrics}
            disabled={metricsLoading}
          >
            <Activity size={14} color="#38bdf8" />
            {metricsText !== null
              ? "收起 Prometheus /metrics"
              : metricsLoading
              ? "读取中..."
              : "查看 Prometheus /metrics"}
          </button>
          <button
            type="button"
            className="btn-ghost"
            onClick={() => loadData()}
            disabled={loading}
          >
            <RefreshCw size={14} className={loading ? "spin-slow" : ""} />
            刷新指标
          </button>
        </div>
      </div>

      {metricsText !== null && (
        <div className="glass-panel" style={{ padding: 16 }}>
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              marginBottom: 8,
            }}
          >
            <span className="font-mono" style={{ fontSize: 12.5, color: "#7dd3fc", fontWeight: 600 }}>
              GET /metrics · Prometheus 原始抓取指标
            </span>
            <button
              type="button"
              className="btn-ghost"
              style={{ padding: "3px 9px", fontSize: 11.5 }}
              onClick={() => setMetricsText(null)}
            >
              关闭
            </button>
          </div>
          <pre
            className="glass-subcard font-mono"
            style={{
              margin: 0,
              padding: 12,
              fontSize: 11.5,
              maxHeight: 260,
              overflow: "auto",
              color: "#cbd5e1",
              lineHeight: 1.5,
            }}
          >
            {metricsText}
          </pre>
        </div>
      )}

      {error && (
        <div
          className="glass-panel"
          style={{
            padding: "12px 16px",
            borderColor: "rgba(251,113,133,0.45)",
            color: "#fda4af",
            fontSize: 13,
          }}
        >
          无法读取监控接口：{error}（可切换右上角「离线 3D 演示」预览）
        </div>
      )}

      {monitor && (
        <>
          {/* Platform Health Summary KPIs */}
          <div className="cards-grid-4">
            <TiltCard3D>
              <div style={{ padding: 16 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, color: "var(--text-muted)" }}>
                  <Cpu size={14} color="#38bdf8" />
                  在线教育 Agent 节点
                </div>
                <div className="font-mono" style={{ fontSize: 28, fontWeight: 700, color: "#7dd3fc", marginTop: 6 }}>
                  {agentEntries.length}
                </div>
                <div style={{ fontSize: 11.5, color: "var(--text-secondary)", marginTop: 2 }}>
                  累计协同服务 {totalRequests} 次请求
                </div>
              </div>
            </TiltCard3D>

            <TiltCard3D>
              <div style={{ padding: 16 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, color: "var(--text-muted)" }}>
                  <CheckCircle2 size={14} color="#34d399" />
                  平台加权成功率
                </div>
                <div className="font-mono" style={{ fontSize: 28, fontWeight: 700, color: "#34d399", marginTop: 6 }}>
                  {(weightedSuccess * 100).toFixed(1)}%
                </div>
                <div style={{ fontSize: 11.5, color: "var(--text-secondary)", marginTop: 2 }}>
                  Z-score 异常检测与动态路由降权保护
                </div>
              </div>
            </TiltCard3D>

            <TiltCard3D>
              <div style={{ padding: 16 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, color: "var(--text-muted)" }}>
                  <Gauge size={14} color="#c084fc" />
                  加权平均响应延迟
                </div>
                <div className="font-mono" style={{ fontSize: 28, fontWeight: 700, color: "#e9d5ff", marginTop: 6 }}>
                  {weightedLatency.toFixed(0)}ms
                </div>
                <div style={{ fontSize: 11.5, color: "var(--text-secondary)", marginTop: 2 }}>
                  含 Milvus 混合检索与多 Agent 并行编排
                </div>
              </div>
            </TiltCard3D>

            <TiltCard3D>
              <div style={{ padding: 16 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, color: "var(--text-muted)" }}>
                  <ShieldCheck size={14} color={openCircuits > 0 ? "#fb7185" : "#34d399"} />
                  三态熔断器状态
                </div>
                <div
                  className="font-mono"
                  style={{
                    fontSize: 24,
                    fontWeight: 700,
                    color: openCircuits > 0 ? "#fb7185" : "#6ee7b7",
                    marginTop: 8,
                  }}
                >
                  {openCircuits > 0 ? `${openCircuits} OPEN` : "ALL CLOSED"}
                </div>
                <div style={{ fontSize: 11.5, color: "var(--text-secondary)", marginTop: 4 }}>
                  活跃告警 {(monitor.active_alerts || []).length} 条
                </div>
              </div>
            </TiltCard3D>
          </div>

          {/* 7 Education Agent Health Cards */}
          <div className="cards-grid-4">
            {agentEntries.map(([key, stat]) => (
              <TiltCard3D key={key}>
                <div style={{ padding: 16 }}>
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      marginBottom: 4,
                      gap: 8,
                    }}
                  >
                    <span style={{ fontWeight: 700, color: "#eef4ff", fontSize: 14 }}>
                      {agentTitle(key)}
                    </span>
                    <span className="badge badge-indigo font-mono">
                      评分 {(stat.routing_score * 100).toFixed(0)}
                    </span>
                  </div>
                  <div
                    className="font-mono"
                    style={{ fontSize: 11, color: "#7dd3fc", marginBottom: 6 }}
                  >
                    {key} · {stat.model}
                  </div>
                  <div
                    style={{
                      fontSize: 12,
                      color: "var(--text-secondary)",
                      marginBottom: 10,
                      lineHeight: 1.4,
                    }}
                  >
                    {stat.role}
                  </div>
                  <div
                    style={{
                      display: "grid",
                      gridTemplateColumns: "1fr 1fr",
                      gap: 8,
                      fontSize: 12,
                    }}
                  >
                    <div>
                      <div style={{ color: "var(--text-muted)", fontSize: 11 }}>
                        成功率
                      </div>
                      <div
                        className="font-mono"
                        style={{ fontWeight: 600, color: "#34d399" }}
                      >
                        {(stat.success_rate * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div>
                      <div style={{ color: "var(--text-muted)", fontSize: 11 }}>
                        平均耗时
                      </div>
                      <div className="font-mono" style={{ fontWeight: 600 }}>
                        {stat.avg_ms.toFixed(0)}ms
                      </div>
                    </div>
                    <div>
                      <div style={{ color: "var(--text-muted)", fontSize: 11 }}>
                        总请求 / 工具数
                      </div>
                      <div className="font-mono">
                        {stat.total} / {stat.available_tools?.length ?? stat.tool_scope?.length ?? 0}
                      </div>
                    </div>
                    <div>
                      <div style={{ color: "var(--text-muted)", fontSize: 11 }}>
                        降权惩罚
                      </div>
                      <div
                        className="font-mono"
                        style={{
                          color: stat.monitor_penalty > 0 ? "#fb7185" : "#94a3b8",
                        }}
                      >
                        {stat.monitor_penalty.toFixed(2)}
                      </div>
                    </div>
                  </div>
                </div>
              </TiltCard3D>
            ))}
          </div>

          {/* Tool Stats + Alerts */}
          <div className="cards-grid-2">
            <div className="glass-panel" style={{ padding: 18 }}>
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 8,
                  marginBottom: 12,
                }}
              >
                <Wrench size={17} color="#38bdf8" />
                <span
                  className="font-display"
                  style={{ fontWeight: 600, fontSize: 15.5 }}
                >
                  MCP 与教育专职工具熔断 / 缓存健康度
                </span>
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                {Object.keys(monitor.tool_stats || {}).length === 0 ? (
                  <div style={{ fontSize: 13, color: "var(--text-muted)" }}>
                    暂无工具调用记录
                  </div>
                ) : (
                  Object.entries(monitor.tool_stats).map(([name, t]) => {
                    const circuit = String(
                      t.circuit_state || "CLOSED"
                    ).toUpperCase();
                    return (
                      <div
                        key={name}
                        className="glass-subcard"
                        style={{ padding: "10px 14px" }}
                      >
                        <div
                          style={{
                            display: "flex",
                            justifyContent: "space-between",
                            alignItems: "center",
                          }}
                        >
                          <span
                            className="font-mono"
                            style={{ fontWeight: 600, fontSize: 13 }}
                          >
                            {name}
                          </span>
                          <span
                            className={`badge font-mono ${
                              circuit === "OPEN"
                                ? "badge-rose"
                                : circuit === "HALF_OPEN"
                                ? "badge-amber"
                                : "badge-emerald"
                            }`}
                          >
                            {circuit}
                          </span>
                        </div>
                        <div
                          style={{
                            display: "flex",
                            gap: 14,
                            marginTop: 6,
                            fontSize: 12,
                            color: "var(--text-secondary)",
                            flexWrap: "wrap",
                          }}
                        >
                          <span>调用: {t.total ?? 0}</span>
                          <span>
                            成功率:{" "}
                            {(((t.success_rate ?? 1) as number) * 100).toFixed(1)}%
                          </span>
                          <span>
                            平均耗时: {Number(t.avg_ms ?? 0).toFixed(1)}ms
                          </span>
                          <span>
                            TTL 缓存命中:{" "}
                            {(((t.cache_hit_rate ?? 0) as number) * 100).toFixed(1)}%
                          </span>
                        </div>
                      </div>
                    );
                  })
                )}
              </div>
            </div>

            <div className="glass-panel" style={{ padding: 18 }}>
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 8,
                  marginBottom: 12,
                }}
              >
                <AlertTriangle size={17} color="#fbbf24" />
                <span
                  className="font-display"
                  style={{ fontWeight: 600, fontSize: 15.5 }}
                >
                  活跃阈值告警与运维优化建议
                </span>
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                {(monitor.active_alerts || []).length === 0 ? (
                  <div
                    className="glass-subcard"
                    style={{
                      padding: 12,
                      display: "flex",
                      alignItems: "center",
                      gap: 8,
                      color: "#6ee7b7",
                      fontSize: 13,
                    }}
                  >
                    <CheckCircle2 size={16} />
                    当前系统无活跃阈值告警，所有指标处于基线正常区间
                  </div>
                ) : (
                  monitor.active_alerts.map((a, idx) => (
                    <div
                      key={idx}
                      className="glass-subcard"
                      style={{
                        padding: 12,
                        borderColor: "rgba(251,113,133,0.4)",
                      }}
                    >
                      <div
                        style={{
                          fontWeight: 600,
                          fontSize: 13,
                          color: "#fda4af",
                        }}
                      >
                        {a.message}
                      </div>
                      <div
                        className="font-mono"
                        style={{
                          fontSize: 11.5,
                          color: "var(--text-muted)",
                          marginTop: 4,
                        }}
                      >
                        {a.metric} · {a.severity}
                      </div>
                    </div>
                  ))
                )}

                {(monitor.suggestions || []).map((s, idx) => (
                  <div key={idx} className="glass-subcard" style={{ padding: 12 }}>
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        gap: 8,
                      }}
                    >
                      <span style={{ fontWeight: 600, fontSize: 13 }}>
                        {s.title}
                      </span>
                      <span className="badge badge-amber font-mono">
                        P{s.priority}
                      </span>
                    </div>
                    <div
                      style={{
                        fontSize: 12,
                        color: "var(--text-secondary)",
                        marginTop: 5,
                        whiteSpace: "pre-wrap",
                        lineHeight: 1.5,
                      }}
                    >
                      {s.action}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </>
      )}

      {/* Recent Tool Traces + Request ID Lookup */}
      <div className="glass-panel" style={{ padding: 18 }}>
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 12,
            marginBottom: 12,
            flexWrap: "wrap",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <Activity size={17} color="#c084fc" />
            <span
              className="font-display"
              style={{ fontWeight: 600, fontSize: 15.5 }}
            >
              请求级多 Agent 与工具调用轨迹回放 (GET /trace/tools)
            </span>
          </div>

          <form
            onSubmit={handleLookupTrace}
            style={{ display: "flex", alignItems: "center", gap: 8 }}
          >
            <input
              className="input-glass font-mono"
              style={{ width: 210, padding: "6px 10px", fontSize: 12 }}
              value={lookupId}
              onChange={(e) => setLookupId(e.target.value)}
              placeholder="按 request_id 精准回放..."
            />
            <button
              type="submit"
              className="btn-ghost"
              style={{ padding: "6px 11px", fontSize: 12 }}
            >
              <Search size={13} />
              查询
            </button>
          </form>
        </div>

        {lookupMsg && (
          <div
            style={{
              fontSize: 12,
              color: "#7dd3fc",
              marginBottom: 10,
            }}
          >
            {lookupMsg}
          </div>
        )}

        {traces.length === 0 ? (
          <div style={{ fontSize: 13, color: "var(--text-muted)" }}>
            暂无请求轨迹，先去「3D 辅导中枢」发送一条学习问题试试。
          </div>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            {traces.map((tr) => {
              const isOpen = selectedTrace?.request_id === tr.request_id;
              return (
                <div
                  key={tr.request_id}
                  className="glass-subcard"
                  style={{
                    padding: "12px 14px",
                    cursor: "pointer",
                    borderColor: isOpen ? "rgba(56,189,248,0.65)" : undefined,
                  }}
                  onClick={() => setSelectedTrace(isOpen ? null : tr)}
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
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: 8,
                        flexWrap: "wrap",
                      }}
                    >
                      <span
                        className="font-mono"
                        style={{
                          color: "#7dd3fc",
                          fontWeight: 600,
                          fontSize: 12.5,
                        }}
                      >
                        {tr.request_id}
                      </span>
                      {tr.primary_agent && (
                        <span className="badge badge-cyan">
                          主路由: {tr.primary_agent}
                        </span>
                      )}
                      {(tr.supporting_agents || []).map((sa) => (
                        <span key={sa} className="badge badge-indigo">
                          +协同: {sa}
                        </span>
                      ))}
                      {tr.intent && (
                        <span className="badge badge-violet font-mono">
                          {tr.intent}
                        </span>
                      )}
                      {tr.escalated && (
                        <span className="badge badge-rose">已转接人工</span>
                      )}
                      {tr.interrupted && (
                        <span className="badge badge-amber">审批挂起</span>
                      )}
                      {tr.reflexion_retried && (
                        <span className="badge badge-violet">Reflexion 重试</span>
                      )}
                    </div>
                    <div
                      className="font-mono"
                      style={{ fontSize: 12, color: "var(--text-secondary)" }}
                    >
                      {tr.latency_ms}ms · {tr.tool_calls?.length || 0} 次工具调用
                    </div>
                  </div>

                  {isOpen && (
                    <div
                      style={{
                        marginTop: 10,
                        paddingTop: 10,
                        borderTop: "1px dashed rgba(148,163,184,0.2)",
                        display: "flex",
                        flexDirection: "column",
                        gap: 7,
                      }}
                    >
                      {tr.graph_trace && tr.graph_trace.length > 0 && (
                        <div style={{ display: "flex", gap: 5, flexWrap: "wrap", alignItems: "center", marginBottom: 4 }}>
                          <span style={{ fontSize: 11, color: "var(--text-muted)" }}>
                            LangGraph 轨迹：
                          </span>
                          {tr.graph_trace.map((step, sIdx) => (
                            <span key={`${step}-${sIdx}`} className="badge badge-cyan font-mono" style={{ fontSize: 10.5 }}>
                              {step}
                            </span>
                          ))}
                        </div>
                      )}
                      {(tr.tool_calls || []).map((tc, i) => (
                        <div
                          key={i}
                          style={{
                            display: "flex",
                            alignItems: "center",
                            justifyContent: "space-between",
                            fontSize: 12,
                            gap: 8,
                            flexWrap: "wrap",
                          }}
                        >
                          <div
                            style={{
                              display: "flex",
                              alignItems: "center",
                              gap: 6,
                              flexWrap: "wrap",
                            }}
                          >
                            <ShieldCheck
                              size={13}
                              color={tc.success === false ? "#fb7185" : "#34d399"}
                            />
                            <span className="font-mono">
                              {tc.tool_name || "tool"}
                            </span>
                            {tc.agent && (
                              <span className="badge badge-indigo">
                                {tc.agent}
                              </span>
                            )}
                            {tc.cached && (
                              <span className="badge badge-emerald">CACHE</span>
                            )}
                            {tc.reranked && (
                              <span className="badge badge-cyan">RERANK</span>
                            )}
                            {tc.fallback_used && (
                              <span className="badge badge-amber">FALLBACK</span>
                            )}
                          </div>
                          <span
                            className="font-mono"
                            style={{ color: "var(--text-secondary)" }}
                          >
                            {tc.latency_ms ?? 0}ms
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
