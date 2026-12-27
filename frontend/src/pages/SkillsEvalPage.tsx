import { useEffect, useState } from "react";
import {
  AlertTriangle,
  Award,
  BookOpen,
  CheckCircle,
  CheckCircle2,
  Play,
  RefreshCw,
  XCircle,
} from "lucide-react";
import { echoMindApi } from "../api/client";
import { MOCK_EVAL, MOCK_SKILLS } from "../api/mockData";
import { TiltCard3D } from "../components/TiltCard3D";
import type { EvalRunResponse, SkillsResponse } from "../types/echomind";

interface SkillsEvalPageProps {
  apiBase: string;
  demoMode: boolean;
}

const SCORE_DIM_LABELS: Record<string, string> = {
  intent_accuracy: "意图识别准确率",
  relevance: "教学相关性",
  accuracy: "学科准确性",
  completeness: "讲解完整性",
  helpfulness: "启发有用性",
  score_5: "5 分制综合评分",
};

const SAMPLE_PRESETS: Array<{ label: string; value: number | null }> = [
  { label: "快速抽检 (12 题)", value: 12 },
  { label: "中等抽检 (30 题)", value: 30 },
  { label: "完整 120 题评测集", value: null },
];

export function SkillsEvalPage({ apiBase, demoMode }: SkillsEvalPageProps) {
  const [skillsData, setSkillsData] = useState<SkillsResponse | null>(
    demoMode ? MOCK_SKILLS : null
  );
  const [reloading, setReloading] = useState(false);

  const [sampleSize, setSampleSize] = useState<number | null>(12);
  const [promotePolicy, setPromotePolicy] = useState<"auto" | "dry_run" | "force">("auto");
  const [promotingBaseline, setPromotingBaseline] = useState(false);
  const [baselineNotice, setBaselineNotice] = useState<string | null>(null);
  const [resultFilter, setResultFilter] = useState<"all" | "passed" | "failed">("all");
  const [evalReport, setEvalReport] = useState<EvalRunResponse | null>(
    demoMode ? MOCK_EVAL : null
  );
  const [runningEval, setRunningEval] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [reloadNotice, setReloadNotice] = useState<string | null>(null);

  const loadSkills = async (signal?: AbortSignal) => {
    if (demoMode) {
      setSkillsData(MOCK_SKILLS);
      setErrorMsg(null);
      if (!evalReport) {
        setEvalReport(MOCK_EVAL);
      }
      return;
    }
    try {
      const res = await echoMindApi.getSkills(apiBase, signal);
      if (signal?.aborted) return;
      setSkillsData(res);
      setErrorMsg(null);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") return;
      setErrorMsg(err instanceof Error ? err.message : "加载 Skills 失败");
    }
  };

  useEffect(() => {
    const controller = new AbortController();
    loadSkills(controller.signal);
    return () => controller.abort();
  }, [apiBase, demoMode]);

  const handleReloadSkills = async () => {
    setReloadNotice(null);
    if (demoMode) {
      setSkillsData(MOCK_SKILLS);
      setReloadNotice("演示模式：已热重载 6 大教育动态 Skills（零重启生效）");
      return;
    }
    setReloading(true);
    setErrorMsg(null);
    try {
      const res = await echoMindApi.reloadSkills(apiBase);
      setSkillsData(res);
      setReloadNotice(`热重载完成：共加载 ${res.count} 个动态教学 Skills`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "热加载 Skills 失败");
    } finally {
      setReloading(false);
    }
  };

  const handleRunEval = async () => {
    setRunningEval(true);
    setErrorMsg(null);
    setBaselineNotice(null);
    const promoteBaselineParam =
      promotePolicy === "auto" ? null : promotePolicy === "force" ? true : false;
    try {
      if (demoMode) {
        await new Promise((r) => setTimeout(r, 520));
        const shouldUpdate =
          promoteBaselineParam === true ||
          (promoteBaselineParam === null && MOCK_EVAL.regressions.length === 0);
        if (sampleSize) {
          const passed = Math.max(1, Math.round(sampleSize * 0.917));
          setEvalReport({
            ...MOCK_EVAL,
            total: sampleSize,
            passed,
            pass_rate: passed / sampleSize,
            baseline_updated: shouldUpdate,
            history_file: `./data/eval/history/eval_${Date.now()}.json`,
          });
        } else {
          setEvalReport({
            ...MOCK_EVAL,
            baseline_updated: shouldUpdate,
            history_file: `./data/eval/history/eval_${Date.now()}.json`,
          });
        }
      } else {
        const payload: { sample_size?: number; promote_baseline?: boolean | null } = {
          promote_baseline: promoteBaselineParam,
        };
        if (sampleSize) {
          payload.sample_size = sampleSize;
        }
        const res = await echoMindApi.runEval(apiBase, payload);
        setEvalReport(res);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "运行评测失败");
    } finally {
      setRunningEval(false);
    }
  };

  const handleManualPromoteBaseline = async () => {
    setPromotingBaseline(true);
    setErrorMsg(null);
    setBaselineNotice(null);
    try {
      if (demoMode) {
        setEvalReport((prev) => (prev ? { ...prev, baseline_updated: true } : prev));
        setBaselineNotice("演示模式：已将最近一次评测结果人工晋升为黄金基线 baseline.json");
      } else {
        const res = await echoMindApi.promoteEvalBaseline(apiBase);
        setEvalReport((prev) =>
          prev
            ? {
                ...prev,
                baseline_updated: res.promoted,
                history_file: res.history_file ?? prev.history_file,
              }
            : prev
        );
        setBaselineNotice(
          `已手动晋升为新黄金基线（通过率 ${(res.pass_rate * 100).toFixed(1)}%，时间戳 ${res.timestamp}）`
        );
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "手动晋升基线失败");
    } finally {
      setPromotingBaseline(false);
    }
  };

  const filteredResults = (evalReport?.results || []).filter((r) => {
    if (resultFilter === "passed") return r.passed;
    if (resultFilter === "failed") return !r.passed;
    return true;
  });

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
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
          {errorMsg}
        </div>
      )}

      {reloadNotice && (
        <div
          className="glass-panel"
          style={{
            padding: "10px 16px",
            borderColor: "rgba(52,211,153,0.45)",
            color: "#6ee7b7",
            fontSize: 13,
          }}
        >
          {reloadNotice}
        </div>
      )}

      {/* Skills Center */}
      <div
        className="glass-panel"
        style={{
          padding: 20,
          display: "flex",
          flexDirection: "column",
          gap: 14,
        }}
      >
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
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <BookOpen size={18} color="#38bdf8" />
              <h2 className="font-display" style={{ margin: 0, fontSize: 18 }}>
                动态教育 Skills 插件中心 ({skillsData?.count ?? 0})
              </h2>
            </div>
            <div
              className="font-mono"
              style={{
                fontSize: 11.5,
                color: "var(--text-muted)",
                marginTop: 4,
              }}
            >
              目录：{skillsData?.root_dir || "./skills"} · 覆盖 6 大教学场景规范 · 支持运行时零重启热更新
            </div>
          </div>

          <button
            type="button"
            className="btn-primary"
            onClick={handleReloadSkills}
            disabled={reloading}
          >
            <RefreshCw size={14} className={reloading ? "spin-slow" : ""} />
            {reloading ? "扫描中..." : "热重载 Skills (POST /skills/reload)"}
          </button>
        </div>

        <div className="cards-grid-4">
          {(skillsData?.skills || []).map((skill) => (
            <TiltCard3D key={skill.name}>
              <div
                style={{
                  padding: 16,
                  display: "flex",
                  flexDirection: "column",
                  gap: 8,
                  height: "100%",
                }}
              >
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    gap: 8,
                    minWidth: 0,
                  }}
                >
                  <span
                    className="font-mono"
                    style={{
                      fontWeight: 700,
                      fontSize: 13,
                      color: "#7dd3fc",
                      overflowWrap: "anywhere",
                    }}
                  >
                    {skill.name}
                  </span>
                  <span
                    className={`badge ${
                      skill.enabled ? "badge-emerald" : "badge-rose"
                    }`}
                  >
                    {skill.enabled ? "启用" : "停用"}
                  </span>
                </div>
                <div
                  style={{
                    fontSize: 12.5,
                    color: "var(--text-secondary)",
                    lineHeight: 1.5,
                  }}
                >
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
                <div
                  className="font-mono"
                  style={{
                    fontSize: 11,
                    color: "var(--text-muted)",
                    marginTop: "auto",
                    overflowWrap: "anywhere",
                  }}
                >
                  {skill.content_chars} 字符 · {skill.path}
                </div>
              </div>
            </TiltCard3D>
          ))}
        </div>
      </div>

      {/* Evaluation Lab */}
      <div
        className="glass-panel"
        style={{
          padding: 20,
          display: "flex",
          flexDirection: "column",
          gap: 16,
        }}
      >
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
            <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <Award size={18} color="#c084fc" />
              <h2 className="font-display" style={{ margin: 0, fontSize: 18 }}>
                LLM-as-Judge 120 题教育评测与基线回归面板
              </h2>
              <span className="badge badge-violet font-mono">
                内置 {evalReport?.dataset_size ?? 120} 条用例 (100 意图 + 20 辅导对话)
              </span>
            </div>
            <div
              style={{
                fontSize: 12.5,
                color: "var(--text-secondary)",
                marginTop: 4,
              }}
            >
              POST /eval/run · 意图准确率 &amp; Macro-F1 + 四维教学质量评分（相关性 / 准确性 / 完整性 / 启发有用性）+ 5 分制综合分 + 基线回归检测
            </div>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <div style={{ display: "flex", gap: 4 }}>
              {SAMPLE_PRESETS.map((preset) => {
                const active = sampleSize === preset.value;
                return (
                  <button
                    key={preset.label}
                    type="button"
                    className="btn-ghost"
                    style={{
                      padding: "6px 10px",
                      fontSize: 11.5,
                      borderColor: active ? "rgba(56,189,248,0.75)" : undefined,
                      background: active ? "rgba(56,189,248,0.16)" : undefined,
                    }}
                    onClick={() => setSampleSize(preset.value)}
                  >
                    {preset.label}
                  </button>
                );
              })}
            </div>

            <select
              className="input-glass"
              style={{ width: 175, padding: "6px 8px", fontSize: 11.5 }}
              value={promotePolicy}
              onChange={(e) =>
                setPromotePolicy(e.target.value as "auto" | "dry_run" | "force")
              }
              title="控制 baseline.json 的更新策略（退化自动保护）"
            >
              <option value="auto">基线策略：自动护栏</option>
              <option value="dry_run">基线策略：仅试跑不覆写</option>
              <option value="force">基线策略：强制更新基线</option>
            </select>

            <button
              type="button"
              className="btn-primary"
              onClick={handleRunEval}
              disabled={runningEval}
            >
              <Play size={14} />
              {runningEval ? "评测执行中..." : "运行端到端评测"}
            </button>

            <button
              type="button"
              className="btn-ghost"
              onClick={handleManualPromoteBaseline}
              disabled={promotingBaseline || !evalReport}
              title="调用 POST /eval/baseline/promote 显式将最近一次评测报告归档为新黄金基线"
            >
              <CheckCircle2 size={14} color="#34d399" />
              {promotingBaseline ? "晋升中..." : "手动晋升基线"}
            </button>
          </div>
        </div>

        {evalReport && (
          <>
            {/* Score Cards (Properly handling score_5 vs percentage dimensions!) */}
            <div className="cards-grid-4">
              <TiltCard3D>
                <div style={{ padding: 16 }}>
                  <div style={{ fontSize: 12, color: "var(--text-muted)" }}>
                    本次评测通过率
                  </div>
                  <div
                    className="font-mono"
                    style={{
                      fontSize: 28,
                      fontWeight: 700,
                      color: "#34d399",
                      marginTop: 6,
                    }}
                  >
                    {(evalReport.pass_rate * 100).toFixed(1)}%
                  </div>
                  <div
                    className="font-mono"
                    style={{ fontSize: 12, color: "var(--text-secondary)" }}
                  >
                    {evalReport.passed} / {evalReport.total} 用例通过
                  </div>
                </div>
              </TiltCard3D>

              {Object.entries(evalReport.avg_scores || {}).map(([dim, val]) => {
                const isFiveScale = dim === "score_5" || val > 1.05;
                const pct = isFiveScale
                  ? Math.min(100, (val / 5) * 100)
                  : Math.min(100, val * 100);
                return (
                  <TiltCard3D key={dim}>
                    <div style={{ padding: 16 }}>
                      <div style={{ fontSize: 12, color: "var(--text-muted)" }}>
                        {SCORE_DIM_LABELS[dim] || dim}
                      </div>
                      <div
                        className="font-mono"
                        style={{
                          fontSize: 26,
                          fontWeight: 700,
                          color: isFiveScale ? "#fbbf24" : "#7dd3fc",
                          marginTop: 6,
                        }}
                      >
                        {isFiveScale
                          ? `${val.toFixed(2)} / 5.0`
                          : `${(val * 100).toFixed(1)}%`}
                      </div>
                      <div
                        style={{
                          height: 5,
                          borderRadius: 99,
                          background: "rgba(148,163,184,0.2)",
                          marginTop: 10,
                          overflow: "hidden",
                        }}
                      >
                        <div
                          style={{
                            width: `${pct}%`,
                            height: "100%",
                            borderRadius: 99,
                            background: isFiveScale
                              ? "linear-gradient(90deg, #fbbf24, #34d399)"
                              : "linear-gradient(90deg, #38bdf8, #c084fc)",
                          }}
                        />
                      </div>
                    </div>
                  </TiltCard3D>
                );
              })}
            </div>

            {/* Baseline Regression Check + Recommendations */}
            <div className="cards-grid-2">
              <div className="glass-subcard" style={{ padding: 14 }}>
                <div
                  style={{
                    fontWeight: 600,
                    fontSize: 13,
                    marginBottom: 8,
                    display: "flex",
                    alignItems: "center",
                    gap: 6,
                    flexWrap: "wrap",
                  }}
                >
                  {(evalReport.regressions || []).length === 0 ? (
                    <CheckCircle2 size={15} color="#34d399" />
                  ) : (
                    <AlertTriangle size={15} color="#fb7185" />
                  )}
                  基线回归检测 (Baseline Regression)
                  <span
                    className={`badge font-mono ${
                      evalReport.baseline_updated ? "badge-emerald" : "badge-amber"
                    }`}
                  >
                    {evalReport.baseline_updated
                      ? "baseline.json 已晋升更新"
                      : "旧黄金基线已保护未覆写"}
                  </span>
                </div>
                {evalReport.history_file && (
                  <div
                    className="font-mono"
                    style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 6 }}
                  >
                    历史归档：{evalReport.history_file}
                  </div>
                )}
                {baselineNotice && (
                  <div style={{ fontSize: 12, color: "#6ee7b7", marginBottom: 6 }}>
                    {baselineNotice}
                  </div>
                )}
                {(evalReport.regressions || []).length === 0 ? (
                  <div style={{ fontSize: 12.5, color: "#6ee7b7" }}>
                    未检测到指标回退，所有意图准确率与四维教学质量均优于或持平历史基线。
                  </div>
                ) : (
                  <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                    {evalReport.regressions.map((reg, i) => (
                      <div key={i} style={{ fontSize: 12.5, color: "#fda4af" }}>
                        • {reg}
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {evalReport.recommendations?.length > 0 && (
                <div className="glass-subcard" style={{ padding: 14 }}>
                  <div style={{ fontWeight: 600, fontSize: 13, marginBottom: 8 }}>
                    教学质量优化建议
                  </div>
                  <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                    {evalReport.recommendations.map((rec, i) => (
                      <div
                        key={i}
                        style={{
                          fontSize: 12.5,
                          color: "var(--text-secondary)",
                          lineHeight: 1.5,
                        }}
                      >
                        • {rec}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>

            {/* Case-level Results with Filter */}
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  gap: 8,
                }}
              >
                <span style={{ fontSize: 13, fontWeight: 600 }}>
                  评测用例明细 ({filteredResults.length})
                </span>
                <div style={{ display: "flex", gap: 6 }}>
                  {(
                    [
                      { key: "all", label: "全部" },
                      { key: "passed", label: "已通过" },
                      { key: "failed", label: "未通过" },
                    ] as const
                  ).map((f) => (
                    <button
                      key={f.key}
                      type="button"
                      className="btn-ghost"
                      style={{
                        padding: "3px 9px",
                        fontSize: 11.5,
                        borderColor:
                          resultFilter === f.key
                            ? "rgba(56,189,248,0.7)"
                            : undefined,
                        background:
                          resultFilter === f.key
                            ? "rgba(56,189,248,0.16)"
                            : undefined,
                      }}
                      onClick={() => setResultFilter(f.key)}
                    >
                      {f.label}
                    </button>
                  ))}
                </div>
              </div>

              {filteredResults.map((r) => (
                <div
                  key={r.test_id}
                  className="glass-subcard"
                  style={{
                    padding: "10px 14px",
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    gap: 12,
                    flexWrap: "wrap",
                  }}
                >
                  <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                    {r.passed ? (
                      <CheckCircle size={15} color="#34d399" />
                    ) : (
                      <XCircle size={15} color="#fb7185" />
                    )}
                    <span
                      className="font-mono"
                      style={{ fontWeight: 600, fontSize: 13 }}
                    >
                      {r.test_id}
                    </span>
                    <span style={{ fontSize: 12.5, color: "var(--text-secondary)" }}>
                      {r.detail}
                    </span>
                  </div>
                  <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                    {Object.entries(r.scores || {}).map(([k, v]) => (
                      <span
                        key={k}
                        className={`badge font-mono ${
                          k === "score_5" ? "badge-amber" : "badge-indigo"
                        }`}
                      >
                        {k}: {k === "score_5" ? `${Number(v).toFixed(2)}/5` : Number(v).toFixed(2)}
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
