import { useEffect, useState } from "react";
import {
  Activity,
  Award,
  Cpu,
  Database,
  GitBranch,
  MessageSquareCode,
  PlugZap,
  Sparkles,
} from "lucide-react";
import { echoMindApi, getSavedApiBase, saveApiBase } from "./api/client";
import { MOCK_HEALTH } from "./api/mockData";
import { AmbientStarfield3D } from "./components/AmbientStarfield3D";
import { ChatStudioPage } from "./pages/ChatStudioPage";
import { GovernanceLabPage } from "./pages/GovernanceLabPage";
import { KnowledgeLabPage } from "./pages/KnowledgeLabPage";
import { MonitorTracePage } from "./pages/MonitorTracePage";
import { SkillsEvalPage } from "./pages/SkillsEvalPage";
import type { AgentStat, ToolTraceRecord } from "./types/echomind";

type NavKey = "chat" | "knowledge" | "governance" | "monitor" | "skills";

export function App() {
  const [activeTab, setActiveTab] = useState<NavKey>("chat");
  const [apiBase, setApiBase] = useState<string>(getSavedApiBase);
  const [apiInput, setApiInput] = useState<string>(getSavedApiBase);
  const [backendStatus, setBackendStatus] = useState<"checking" | "online" | "offline">("checking");
  const [demoMode, setDemoMode] = useState<boolean>(false);
  const [agentStats, setAgentStats] = useState<Record<string, AgentStat>>({});
  const [demoTraces, setDemoTraces] = useState<ToolTraceRecord[]>([]);

  const checkHealth = async (targetBase: string) => {
    setBackendStatus("checking");
    try {
      const res = await echoMindApi.health(targetBase);
      setBackendStatus(res.status === "ok" ? "online" : "offline");
      setAgentStats(res.agents || {});
    } catch {
      setBackendStatus("offline");
    }
  };

  useEffect(() => {
    checkHealth(apiBase);
  }, [apiBase]);

  const effectiveAgents = demoMode ? MOCK_HEALTH.agents : agentStats;

  return (
    <>
      <AmbientStarfield3D />

      <div className="app-shell">
        {/* Top Holographic Navbar */}
        <header className="glass-panel topbar">
          <div className="brand-group">
            <div className="brand-orb">
              <Cpu size={20} color="#7dd3fc" />
            </div>
            <div>
              <div
                className="font-display"
                style={{
                  fontSize: 18,
                  fontWeight: 700,
                  letterSpacing: "-0.02em",
                  display: "flex",
                  alignItems: "center",
                  gap: 8,
                }}
              >
                <span>
                  知路 ZhiLu <span style={{ color: "#38bdf8" }}>v3.0</span>
                </span>
                <span className="badge badge-cyan font-mono" style={{ fontSize: 10 }}>
                  LangGraph + Milvus 2.5
                </span>
              </div>
              <div style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
                7 大教育 Agent 协同 · 任务拆解 &amp; 两波 DAG · Reflexion 反思 · 前置安全守卫
              </div>
            </div>
          </div>

          <nav className="nav-tabs" aria-label="主导航">
            <button
              type="button"
              className={`nav-tab ${activeTab === "chat" ? "active" : ""}`}
              onClick={() => setActiveTab("chat")}
            >
              <MessageSquareCode size={15} />
              3D 辅导中枢
            </button>
            <button
              type="button"
              className={`nav-tab ${activeTab === "knowledge" ? "active" : ""}`}
              onClick={() => setActiveTab("knowledge")}
            >
              <Database size={15} />
              Milvus 分层知识库
            </button>
            <button
              type="button"
              className={`nav-tab ${activeTab === "governance" ? "active" : ""}`}
              onClick={() => setActiveTab("governance")}
            >
              <GitBranch size={15} />
              LangGraph &amp; 反思治理
            </button>
            <button
              type="button"
              className={`nav-tab ${activeTab === "monitor" ? "active" : ""}`}
              onClick={() => setActiveTab("monitor")}
            >
              <Activity size={15} />
              监控与轨迹
            </button>
            <button
              type="button"
              className={`nav-tab ${activeTab === "skills" ? "active" : ""}`}
              onClick={() => setActiveTab("skills")}
            >
              <Award size={15} />
              Skills & 120题评测
            </button>
          </nav>

          {/* Backend Connection & Demo Mode Toggle */}
          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <div className="status-pill">
              <span
                className={`status-dot ${
                  demoMode
                    ? "demo"
                    : backendStatus === "online"
                    ? "online"
                    : "offline"
                }`}
              />
              <span>
                {demoMode
                  ? "离线 3D 演示模式"
                  : backendStatus === "online"
                  ? "后端已连接"
                  : backendStatus === "checking"
                  ? "检测中..."
                  : "后端未连接"}
              </span>
            </div>

            <button
              type="button"
              className="btn-ghost"
              style={{
                borderColor: demoMode ? "rgba(251,191,36,0.65)" : undefined,
                background: demoMode ? "rgba(251,191,36,0.14)" : undefined,
              }}
              onClick={() => setDemoMode((v) => !v)}
              title="当本地尚未启动 Redis / Milvus / API Key 时，可开启离线演示完整体验 7 大 Agent 路由、Milvus 混合检索与评测界面"
            >
              <Sparkles size={14} color={demoMode ? "#fbbf24" : "#38bdf8"} />
              {demoMode ? "退出离线演示" : "离线 3D 演示"}
            </button>

            <form
              onSubmit={(e) => {
                e.preventDefault();
                saveApiBase(apiInput);
                setApiBase(apiInput.trim() || "/api");
              }}
              style={{ display: "flex", alignItems: "center", gap: 6 }}
            >
              <input
                className="input-glass font-mono"
                style={{ width: 145, padding: "6px 9px", fontSize: 11.5 }}
                value={apiInput}
                onChange={(e) => setApiInput(e.target.value)}
                placeholder="/api 或 http://localhost:8000"
                title="后端 API 地址（默认 /api 由 Vite 代理到 127.0.0.1:8000）"
              />
              <button
                type="submit"
                className="btn-ghost"
                style={{ padding: "6px 10px" }}
                title="连接并检测 /health"
              >
                <PlugZap size={14} />
              </button>
            </form>
          </div>
        </header>

        {/* Main Active View */}
        <main style={{ flex: 1 }}>
          {activeTab === "chat" && (
            <ChatStudioPage
              apiBase={apiBase}
              demoMode={demoMode}
              agentStats={effectiveAgents}
              onNewTrace={(tr) => setDemoTraces((prev) => [tr, ...prev].slice(0, 20))}
            />
          )}
          {activeTab === "knowledge" && (
            <KnowledgeLabPage apiBase={apiBase} demoMode={demoMode} />
          )}
          {activeTab === "governance" && (
            <GovernanceLabPage apiBase={apiBase} demoMode={demoMode} />
          )}
          {activeTab === "monitor" && (
            <MonitorTracePage
              apiBase={apiBase}
              demoMode={demoMode}
              demoTraces={demoTraces}
            />
          )}
          {activeTab === "skills" && (
            <SkillsEvalPage apiBase={apiBase} demoMode={demoMode} />
          )}
        </main>
      </div>
    </>
  );
}

export default App;
