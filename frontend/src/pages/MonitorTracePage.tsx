import { useEffect, useState } from "react";
import { Activity, AlertTriangle, CheckCircle2, RefreshCw, ShieldCheck, Wrench } from "lucide-react";
import { echoMindApi } from "../api/client";
import { MOCK_MONITOR, MOCK_TRACES } from "../api/mockData";
import { TiltCard3D } from "../components/TiltCard3D";
import type { MonitorResponse, ToolTraceRecord } from "../types/echomind";

interface MonitorTracePageProps {
  apiBase: string;
  demoMode: boolean;
  demoTraces: ToolTraceRecord[];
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
  const [selectedTrace, setSelectedTrace] = useState<ToolTraceRecord | null>(null);

  const loadData = async () => {
    if (demoMode) {
      setMonitor(MOCK_MONITOR);
      setTraces([...demoTraces, ...MOCK_TRACES]);
      setError(null);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const [mRes, tRes] = await Promise.all([
        echoMindApi.getMonitor(apiBase),
        echoMindApi.getRecentToolTraces(apiBase, 20),
      ]);
      setMonitor(mRes);
      setTraces(tRes.items || []);
    } catch (err) {
      setError(err instanceof Error ? err.message : "加载监控数据失败");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, [apiBase, demoMode, demoTraces]);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
        <div>
          <h2 className="font-display" style={{ margin: 0, fontSize: 19 }}>
            在线监控与工具链路追踪
          </h2>
          <div style={{ fontSize: 12.5, color: "var(--text-secondary)", marginTop: 3 }}>
            GET /monitor · GET /trace/tools · 实时路由评分、熔断状态与请求回放
          </div>
        </div>
        <button type="button" className="btn-ghost" onClick={loadData} disabled={loading}>
          <RefreshCw size={14} className={loading ? "spin-slow" : ""} />
          刷新指标
        </button>
      </div>

      {error && (
        <div className="glass-panel" style={{ padding: "12px 16px", borderColor: "rgba(251,113,133,0.45)", color: "#fda4af", fontSize: 13 }}>
          无法读取监控接口：{error}（可切换顶部「离线 3D 演示」预览）
        </div>
      )}

      {/* Agent Cards */}
      {monitor && (
        <>
          <div className="cards-grid-4">
            {Object.entries(monitor.agent_stats || {}).map(([key, stat]) => (
              <TiltCard3D key={key}>
                <div style={{ padding: 16 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
                    <span className="font-mono" style={{ fontWeight: 700, color: "#7dd3fc" }}>
                      {key}
                    </span>
                    <span className="badge badge-indigo font-mono">
                      score {(stat.routing_score * 100).toFixed(0)}
                    </span>
                  </div>
                  <div style={{ fontSize: 12, color: "var(--text-secondary)", marginBottom: 10 }}>
                    {stat.role}
                  </div>
                  <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8, fontSize: 12 }}>
                    <div>
                      <div style={{ color: "var(--text-muted)", fontSize: 11 }}>成功率</div>
                      <div className="font-mono" style={{ fontWeight: 600, color: "#34d399" }}>
                        {(stat.success_rate * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div>
                      <div style={{ color: "var(--text-muted)", fontSize: 11 }}>平均耗时</div>
                      <div className="font-mono" style={{ fontWeight: 600 }}>
                        {stat.avg_ms.toFixed(0)}ms
                      </div>
                    </div>
                    <div>
                      <div style={{ color: "var(--text-muted)", fontSize: 11 }}>总请求</div>
                      <div className="font-mono">{stat.total}</div>
                    </div>
                    <div>
                      <div style={{ color: "var(--text-muted)", fontSize: 11 }}>降权惩罚</div>
                      <div className="font-mono" style={{ color: stat.monitor_penalty > 0 ? "#fb7185" : "#94a3b8" }}>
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
              <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 12 }}>
                <Wrench size={17} color="#38bdf8" />
                <span className="font-display" style={{ fontWeight: 600, fontSize: 15.5 }}>
                  MCP 工具熔断与缓存健康度
                </span>
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                {Object.keys(monitor.tool_stats || {}).length === 0 ? (
                  <div style={{ fontSize: 13, color: "var(--text-muted)" }}>暂无工具调用记录</div>
                ) : (
                  Object.entries(monitor.tool_stats).map(([name, t]) => (
                    <div key={name} className="glass-subcard" style={{ padding: "10px 14px" }}>
                      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                        <span className="font-mono" style={{ fontWeight: 600, fontSize: 13 }}>{name}</span>
                        <span
                          className={`badge font-mono ${
                            t.circuit_state === "OPEN"
                              ? "badge-rose"
                              : t.circuit_state === "HALF_OPEN"
                              ? "badge-amber"
                              : "badge-emerald"
                          }`}
                        >
                          {t.circuit_state || "CLOSED"}
                        </span>
                      </div>
                      <div style={{ display: "flex", gap: 14, marginTop: 6, fontSize: 12, color: "var(--text-secondary)", flexWrap: "wrap" }}>
                        <span>调用: {t.total ?? 0}</span>
                        <span>成功率: {(((t.success_rate ?? 1) as number) * 100).toFixed(1)}%</span>
                        <span>平均耗时: {Number(t.avg_ms ?? 0).toFixed(1)}ms</span>
                        <span>缓存命中: {(((t.cache_hit_rate ?? 0) as number) * 100).toFixed(1)}%</span>
                      </div>
                    </div>
                  ))
                )}
              </div>
            </div>

            <div className="glass-panel" style={{ padding: 18 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 12 }}>
                <AlertTriangle size={17} color="#fbbf24" />
                <span className="font-display" style={{ fontWeight: 600, fontSize: 15.5 }}>
                  活跃告警与优化建议
                </span>
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                {(monitor.active_alerts || []).length === 0 ? (
                  <div className="glass-subcard" style={{ padding: 12, display: "flex", alignItems: "center", gap: 8, color: "#6ee7b7", fontSize: 13 }}>
                    <CheckCircle2 size={16} />
                    当前系统无活跃阈值告警
                  </div>
                ) : (
                  monitor.active_alerts.map((a, idx) => (
                    <div key={idx} className="glass-subcard" style={{ padding: 12, borderColor: "rgba(251,113,133,0.4)" }}>
                      <div style={{ fontWeight: 600, fontSize: 13, color: "#fda4af" }}>{a.message}</div>
                      <div className="font-mono" style={{ fontSize: 11.5, color: "var(--text-muted)", marginTop: 4 }}>
                        {a.metric} · {a.severity}
                      </div>
                    </div>
                  ))
                )}

                {(monitor.suggestions || []).map((s, idx) => (
                  <div key={idx} className="glass-subcard" style={{ padding: 12 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                      <span style={{ fontWeight: 600, fontSize: 13 }}>{s.title}</span>
                      <span className="badge badge-amber font-mono">P{s.priority}</span>
                    </div>
                    <div style={{ fontSize: 12, color: "var(--text-secondary)", marginTop: 5, whiteSpace: "pre-wrap" }}>
                      {s.action}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </>
      )}

      {/* Recent Tool Traces */}
      <div className="glass-panel" style={{ padding: 18 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 12 }}>
          <Activity size={17} color="#c084fc" />
          <span className="font-display" style={{ fontWeight: 600, fontSize: 15.5 }}>
            最近请求级工具轨迹 (GET /trace/tools)
          </span>
        </div>

        {traces.length === 0 ? (
          <div style={{ fontSize: 13, color: "var(--text-muted)" }}>
            暂无请求轨迹，先去对话台发送一条消息试试。
          </div>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            {traces.map((tr) => (
              <div
                key={tr.request_id}
                className="glass-subcard"
                style={{
                  padding: "12px 14px",
                  cursor: "pointer",
                  borderColor:
                    selectedTrace?.request_id === tr.request_id
                      ? "rgba(56,189,248,0.65)"
                      : undefined,
                }}
                onClick={() =>
                  setSelectedTrace(
                    selectedTrace?.request_id === tr.request_id ? null : tr
                  )
                }
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                    <span className="font-mono" style={{ color: "#7dd3fc", fontWeight: 600, fontSize: 12.5 }}>
                      {tr.request_id}
                    </span>
                    {tr.primary_agent && <span className="badge badge-cyan">{tr.primary_agent}</span>}
                    {tr.intent && <span className="badge badge-violet font-mono">{tr.intent}</span>}
                    {tr.escalated && <span className="badge badge-rose">已升级</span>}
                  </div>
                  <div className="font-mono" style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                    {tr.latency_ms}ms · {tr.tool_calls?.length || 0} 次工具调用
                  </div>
                </div>

                {selectedTrace?.request_id === tr.request_id && (
                  <div style={{ marginTop: 10, paddingTop: 10, borderTop: "1px dashed rgba(148,163,184,0.2)", display: "flex", flexDirection: "column", gap: 6 }}>
                    {(tr.tool_calls || []).map((tc, i) => (
                      <div key={i} style={{ display: "flex", alignItems: "center", justifyContent: "space-between", fontSize: 12, gap: 8 }}>
                        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                          <ShieldCheck size={13} color={tc.success === false ? "#fb7185" : "#34d399"} />
                          <span className="font-mono">{tc.tool_name || "tool"}</span>
                          {tc.agent && <span className="badge badge-indigo">{tc.agent}</span>}
                          {tc.cached && <span className="badge badge-emerald">CACHE</span>}
                          {tc.reranked && <span className="badge badge-cyan">RERANK</span>}
                          {tc.fallback_used && <span className="badge badge-amber">FALLBACK</span>}
                        </div>
                        <span className="font-mono" style={{ color: "var(--text-secondary)" }}>
                          {tc.latency_ms ?? 0}ms
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
