import { useEffect, useState } from "react";
import { Award, BookOpen, CheckCircle, Play, RefreshCw, XCircle } from "lucide-react";
import { echoMindApi } from "../api/client";
import { MOCK_EVAL, MOCK_SKILLS } from "../api/mockData";
import { TiltCard3D } from "../components/TiltCard3D";
import type { EvalRunResponse, SkillsResponse } from "../types/echomind";

interface SkillsEvalPageProps {
  apiBase: string;
  demoMode: boolean;
}

export function SkillsEvalPage({ apiBase, demoMode }: SkillsEvalPageProps) {
  const [skillsData, setSkillsData] = useState<SkillsResponse | null>(
    demoMode ? MOCK_SKILLS : null
  );
  const [reloading, setReloading] = useState(false);

  const [evalReport, setEvalReport] = useState<EvalRunResponse | null>(
    demoMode ? MOCK_EVAL : null
  );
  const [runningEval, setRunningEval] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadSkills = async () => {
    if (demoMode) {
      setSkillsData(MOCK_SKILLS);
      return;
    }
    try {
      const res = await echoMindApi.getSkills(apiBase);
      setSkillsData(res);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "加载 Skills 失败");
    }
  };

  useEffect(() => {
    loadSkills();
  }, [apiBase, demoMode]);

  const handleReloadSkills = async () => {
    if (demoMode) {
      setSkillsData(MOCK_SKILLS);
      return;
    }
    setReloading(true);
    setErrorMsg(null);
    try {
      const res = await echoMindApi.reloadSkills(apiBase);
      setSkillsData(res);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "热加载 Skills 失败");
    } finally {
      setReloading(false);
    }
  };

  const handleRunEval = async () => {
    setRunningEval(true);
    setErrorMsg(null);
    try {
      if (demoMode) {
        await new Promise((r) => setTimeout(r, 800));
        setEvalReport(MOCK_EVAL);
      } else {
        const res = await echoMindApi.runEval(apiBase);
        setEvalReport(res);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "运行评测失败");
    } finally {
      setRunningEval(false);
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      {errorMsg && (
        <div className="glass-panel" style={{ padding: "10px 16px", borderColor: "rgba(251,113,133,0.45)", color: "#fda4af", fontSize: 13 }}>
          {errorMsg}
        </div>
      )}

      {/* Skills Center */}
      <div className="glass-panel" style={{ padding: 20, display: "flex", flexDirection: "column", gap: 14 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <BookOpen size={18} color="#38bdf8" />
              <h2 className="font-display" style={{ margin: 0, fontSize: 18 }}>
                动态 Skills 业务规范中心 ({skillsData?.count ?? 0})
              </h2>
            </div>
            <div className="font-mono" style={{ fontSize: 11.5, color: "var(--text-muted)", marginTop: 4 }}>
              目录：{skillsData?.root_dir || "./skills"} · 支持运行时热更新无需重启服务
            </div>
          </div>

          <button type="button" className="btn-primary" onClick={handleReloadSkills} disabled={reloading}>
            <RefreshCw size={14} className={reloading ? "spin-slow" : ""} />
            {reloading ? "扫描中..." : "热重载 Skills (POST /skills/reload)"}
          </button>
        </div>

        <div className="cards-grid-4">
          {(skillsData?.skills || []).map((skill) => (
            <TiltCard3D key={skill.name}>
              <div style={{ padding: 16, display: "flex", flexDirection: "column", gap: 8 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, minWidth: 0 }}>
                  <span className="font-mono" style={{ fontWeight: 700, fontSize: 13, color: "#7dd3fc", overflowWrap: "anywhere" }}>
                    {skill.name}
                  </span>
                  <span className={`badge ${skill.enabled ? "badge-emerald" : "badge-rose"}`}>
                    {skill.enabled ? "启用" : "停用"}
                  </span>
                </div>
                <div style={{ fontSize: 12.5, color: "var(--text-secondary)", lineHeight: 1.5 }}>
                  {skill.description || "无描述"}
                </div>
                <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
                  {skill.agents.map((a) => (
                    <span key={a} className="badge badge-indigo">
                      agent: {a}
                    </span>
                  ))}
                  {skill.keywords.slice(0, 5).map((kw) => (
                    <span key={kw} className="badge badge-cyan">
                      {kw}
                    </span>
                  ))}
                </div>
                <div className="font-mono" style={{ fontSize: 11, color: "var(--text-muted)", marginTop: "auto", overflowWrap: "anywhere" }}>
                  {skill.content_chars} 字符 · {skill.path}
                </div>
              </div>
            </TiltCard3D>
          ))}
        </div>
      </div>

      {/* Evaluation Lab */}
      <div className="glass-panel" style={{ padding: 20, display: "flex", flexDirection: "column", gap: 16 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <Award size={18} color="#c084fc" />
              <h2 className="font-display" style={{ margin: 0, fontSize: 18 }}>
                LLM-as-Judge 端到端评测面板
              </h2>
            </div>
            <div style={{ fontSize: 12.5, color: "var(--text-secondary)", marginTop: 4 }}>
              POST /eval/run · 自动评估意图准确率 + 相关性 / 准确性 / 完整性 / 有用性四维质量评分
            </div>
          </div>

          <button type="button" className="btn-primary" onClick={handleRunEval} disabled={runningEval}>
            <Play size={14} />
            {runningEval ? "评测执行中..." : "运行内置端到端评测"}
          </button>
        </div>

        {evalReport && (
          <>
            <div className="cards-grid-4">
              <TiltCard3D>
                <div style={{ padding: 16 }}>
                  <div style={{ fontSize: 12, color: "var(--text-muted)" }}>总通过率</div>
                  <div className="font-mono" style={{ fontSize: 28, fontWeight: 700, color: "#34d399", marginTop: 6 }}>
                    {(evalReport.pass_rate * 100).toFixed(1)}%
                  </div>
                  <div className="font-mono" style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                    {evalReport.passed} / {evalReport.total} 用例通过
                  </div>
                </div>
              </TiltCard3D>

              {Object.entries(evalReport.avg_scores || {}).map(([dim, val]) => (
                <TiltCard3D key={dim}>
                  <div style={{ padding: 16 }}>
                    <div style={{ fontSize: 12, color: "var(--text-muted)" }}>{dim}</div>
                    <div className="font-mono" style={{ fontSize: 26, fontWeight: 700, color: "#7dd3fc", marginTop: 6 }}>
                      {(val * 100).toFixed(1)}%
                    </div>
                    <div style={{ height: 5, borderRadius: 99, background: "rgba(148,163,184,0.2)", marginTop: 10 }}>
                      <div
                        style={{
                          width: `${Math.min(100, val * 100)}%`,
                          height: "100%",
                          borderRadius: 99,
                          background: "linear-gradient(90deg, #38bdf8, #c084fc)",
                        }}
                      />
                    </div>
                  </div>
                </TiltCard3D>
              ))}
            </div>

            {evalReport.recommendations?.length > 0 && (
              <div className="glass-subcard" style={{ padding: 14 }}>
                <div style={{ fontWeight: 600, fontSize: 13, marginBottom: 6 }}>优化建议</div>
                {evalReport.recommendations.map((rec, i) => (
                  <div key={i} style={{ fontSize: 12.5, color: "var(--text-secondary)" }}>
                    • {rec}
                  </div>
                ))}
              </div>
            )}

            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              {evalReport.results.map((r) => (
                <div key={r.test_id} className="glass-subcard" style={{ padding: "10px 14px", display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                    {r.passed ? (
                      <CheckCircle size={15} color="#34d399" />
                    ) : (
                      <XCircle size={15} color="#fb7185" />
                    )}
                    <span className="font-mono" style={{ fontWeight: 600, fontSize: 13 }}>
                      {r.test_id}
                    </span>
                    <span style={{ fontSize: 12.5, color: "var(--text-secondary)" }}>{r.detail}</span>
                  </div>
                  <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                    {Object.entries(r.scores || {}).map(([k, v]) => (
                      <span key={k} className="badge badge-indigo font-mono">
                        {k}: {Number(v).toFixed(2)}
                      </span>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
