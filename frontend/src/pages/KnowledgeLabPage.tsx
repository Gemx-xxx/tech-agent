import { useEffect, useState } from "react";
import {
  Cpu,
  Database,
  FileUp,
  Layers,
  PlusCircle,
  RefreshCw,
  Search,
  Sparkles,
  Zap,
} from "lucide-react";
import { echoMindApi } from "../api/client";
import {
  MOCK_KNOWLEDGE_STATS,
  MOCK_SEARCH,
  buildMockSearchResponse,
} from "../api/mockData";
import { TiltCard3D } from "../components/TiltCard3D";
import type {
  KnowledgeBackendInfo,
  KnowledgeLayerKey,
  SearchResponse,
} from "../types/echomind";

interface KnowledgeLabPageProps {
  apiBase: string;
  demoMode: boolean;
}

const LAYER_META: Array<{
  key: KnowledgeLayerKey;
  label: string;
  desc: string;
  color: string;
  badgeClass: string;
}> = [
  {
    key: "textbook",
    label: "教材核心层",
    desc: "核心概念、定理推导与高频易错辨析",
    color: "#38bdf8",
    badgeClass: "badge-cyan",
  },
  {
    key: "homework_bank",
    label: "作业错题库",
    desc: "分步解题启发、五类错因诊断与变式题",
    color: "#34d399",
    badgeClass: "badge-emerald",
  },
  {
    key: "exam_guide",
    label: "考纲攻略层",
    desc: "408 / 考研 / CET-6 考纲分值与冲刺策略",
    color: "#c084fc",
    badgeClass: "badge-violet",
  },
  {
    key: "course_catalog",
    label: "课程目录层",
    desc: "分层选课体系、先修条件与进阶路线",
    color: "#fbbf24",
    badgeClass: "badge-amber",
  },
];

const LAYER_LABEL_MAP: Record<string, string> = Object.fromEntries(
  LAYER_META.map((m) => [m.key, `${m.label} (${m.key})`])
);

const QUICK_QUERIES: Array<{ label: string; query: string; layer: string }> = [
  {
    label: "408 考纲 + 动态规划",
    query: "考研408分值分布与动态规划状态转移",
    layer: "all",
  },
  {
    label: "高数导数几何意义",
    query: "导数的几何意义与驻点极值判定易错点",
    layer: "textbook",
  },
  {
    label: "0-1 背包错题诊断",
    query: "0-1 背包一维滚动数组为什么必须逆序遍历",
    layer: "homework_bank",
  },
  {
    label: "动态规划刷题课程",
    query: "推荐一门动态规划和图论的进阶刷题课",
    layer: "course_catalog",
  },
];

const SUBJECT_PRESETS = [
  "全部",
  "高等数学",
  "数据结构与算法",
  "计算机408",
  "英语",
  "计算机网络",
  "操作系统",
  "通用",
];

export function KnowledgeLabPage({ apiBase, demoMode }: KnowledgeLabPageProps) {
  const [totalChunks, setTotalChunks] = useState<number>(
    demoMode ? MOCK_KNOWLEDGE_STATS.total_chunks : 0
  );
  const [layerStats, setLayerStats] = useState<Record<string, number>>(
    demoMode ? MOCK_KNOWLEDGE_STATS.layers || {} : {}
  );
  const [backendInfo, setBackendInfo] = useState<KnowledgeBackendInfo | null>(
    demoMode ? MOCK_KNOWLEDGE_STATS.backend || null : null
  );
  const [loadingStats, setLoadingStats] = useState(false);

  const [query, setQuery] = useState("考研408分值分布与动态规划状态转移");
  const [searchLayer, setSearchLayer] = useState<string>("all");
  const [searchSubject, setSearchSubject] = useState<string>("全部");
  const [topK, setTopK] = useState(5);
  const [searching, setSearching] = useState(false);
  const [searchRes, setSearchRes] = useState<SearchResponse | null>(
    demoMode ? MOCK_SEARCH : null
  );

  const [docTitle, setDocTitle] = useState("");
  const [docLayer, setDocLayer] = useState<KnowledgeLayerKey>("textbook");
  const [docSubject, setDocSubject] = useState("高等数学");
  const [docContent, setDocContent] = useState("");
  const [saving, setSaving] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadStats = async (signal?: AbortSignal) => {
    if (demoMode) {
      setTotalChunks(MOCK_KNOWLEDGE_STATS.total_chunks);
      setLayerStats(MOCK_KNOWLEDGE_STATS.layers || {});
      setBackendInfo(MOCK_KNOWLEDGE_STATS.backend || null);
      setErrorMsg(null);
      if (!searchRes) {
        setSearchRes(MOCK_SEARCH);
      }
      return;
    }
    setLoadingStats(true);
    setErrorMsg(null);
    try {
      const res = await echoMindApi.getKnowledgeStats(apiBase, signal);
      if (signal?.aborted) return;
      setTotalChunks(res.total_chunks);
      setLayerStats(res.layers || {});
      setBackendInfo(res.backend || null);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") return;
      setErrorMsg(err instanceof Error ? err.message : "加载知识库统计失败");
    } finally {
      if (!signal?.aborted) setLoadingStats(false);
    }
  };

  useEffect(() => {
    const controller = new AbortController();
    loadStats(controller.signal);
    return () => controller.abort();
  }, [apiBase, demoMode]);

  const executeSearch = async (
    qOverride?: string,
    layerOverride?: string,
    subjectOverride?: string
  ) => {
    const q = (qOverride ?? query).trim();
    const targetLayer = layerOverride ?? searchLayer;
    const targetSubject = subjectOverride ?? searchSubject;
    if (!q) return;
    setSearching(true);
    setStatusMsg(null);
    setErrorMsg(null);
    try {
      if (demoMode) {
        await new Promise((r) => setTimeout(r, 320));
        setSearchRes(buildMockSearchResponse(q, topK, targetLayer, targetSubject));
      } else {
        const res = await echoMindApi.searchKnowledge(
          apiBase,
          q,
          topK,
          targetLayer,
          targetSubject
        );
        setSearchRes(res);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "检索失败");
    } finally {
      setSearching(false);
    }
  };

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    await executeSearch();
  };

  const handleAddDoc = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!docTitle.trim() || !docContent.trim()) return;
    setSaving(true);
    setStatusMsg(null);
    setErrorMsg(null);
    try {
      if (demoMode) {
        const added = Math.max(1, Math.ceil(docContent.trim().length / 450));
        setTotalChunks((c) => c + added);
        setLayerStats((prev) => ({
          ...prev,
          [docLayer]: (prev[docLayer] || 0) + added,
        }));
        setStatusMsg(
          `演示模式：已按 500 字切片 (${added} 片段) 并向量化写入 Milvus 分区 [${docLayer}]（学科：${docSubject}）`
        );
      } else {
        const res = await echoMindApi.addKnowledge(apiBase, [
          {
            title: docTitle.trim(),
            content: docContent.trim(),
            layer: docLayer,
            subject: docSubject.trim() || "通用",
          },
        ]);
        setTotalChunks(res.total_chunks);
        if (res.layers) setLayerStats(res.layers);
        setStatusMsg(res.message);
      }
      setDocTitle("");
      setDocContent("");
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "导入失败");
    } finally {
      setSaving(false);
    }
  };

  const handleUpload = async (file: File | undefined) => {
    if (!file) return;
    setSaving(true);
    setStatusMsg(null);
    setErrorMsg(null);
    try {
      if (demoMode) {
        setTotalChunks((c) => c + 4);
        setLayerStats((prev) => ({
          ...prev,
          [docLayer]: (prev[docLayer] || 0) + 4,
        }));
        setStatusMsg(
          `演示模式：已模拟上传文件 ${file.name} 至 [${docLayer}] 分区（学科：${docSubject}）`
        );
      } else {
        const res = await echoMindApi.uploadKnowledge(
          apiBase,
          file,
          docLayer,
          docSubject
        );
        setTotalChunks(res.total_chunks);
        if (res.layers) setLayerStats(res.layers);
        setStatusMsg(res.message);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "上传失败");
    } finally {
      setSaving(false);
    }
  };

  const emb = backendInfo?.embedding;
  const maxLayerCount = Math.max(
    1,
    ...LAYER_META.map((m) => layerStats[m.key] || 0)
  );

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      {/* Header + Refresh */}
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
            Milvus 2.5+ 分层混合检索知识库实验室
          </h2>
          <div style={{ fontSize: 12.5, color: "var(--text-secondary)", marginTop: 3 }}>
            单表强 Schema · Partition Key (layer) · Dense (HNSW/COSINE) + Sparse (BM25) + 原生 RRF(k=60) + LLM Rerank
          </div>
        </div>
        <button
          type="button"
          className="btn-ghost"
          onClick={() => loadStats()}
          disabled={loadingStats}
        >
          <RefreshCw size={14} className={loadingStats ? "spin-slow" : ""} />
          刷新知识库状态
        </button>
      </div>

      {/* KPI Header: Milvus Storage, Hybrid Engine, Embedding Service, Pipeline */}
      <div className="cards-grid-4">
        <TiltCard3D>
          <div style={{ padding: 18 }}>
            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 8,
                color: "var(--text-secondary)",
                fontSize: 12.5,
              }}
            >
              <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <Database size={15} color="#38bdf8" />
                知识片段总数
              </span>
              <span
                className={`badge font-mono ${
                  backendInfo?.backend === "milvus" ? "badge-emerald" : "badge-amber"
                }`}
              >
                {backendInfo?.backend === "milvus"
                  ? "Milvus 2.5+"
                  : backendInfo?.backend || "待连接"}
              </span>
            </div>
            <div
              className="font-mono"
              style={{
                fontSize: 30,
                fontWeight: 700,
                marginTop: 8,
                color: "#7dd3fc",
              }}
            >
              {totalChunks}
            </div>
            <div
              className="font-mono"
              style={{ fontSize: 11, color: "var(--text-muted)", marginTop: 4 }}
            >
              Collection: {backendInfo?.collection || "zhilu_knowledge_base"}
            </div>
          </div>
        </TiltCard3D>

        <TiltCard3D>
          <div style={{ padding: 18 }}>
            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: 6,
                color: "var(--text-secondary)",
                fontSize: 12.5,
              }}
            >
              <Zap size={15} color="#c084fc" />
              多路混合索引引擎
            </div>
            <div
              className="font-mono"
              style={{ fontSize: 13.5, fontWeight: 600, marginTop: 10, color: "#e9d5ff" }}
            >
              {backendInfo?.dense_index || "HNSW (COSINE)"}
            </div>
            <div
              className="font-mono"
              style={{ fontSize: 12, color: "#6ee7b7", marginTop: 4 }}
            >
              + {backendInfo?.sparse_index || "SPARSE_INVERTED_INDEX (BM25)"}
            </div>
            <div style={{ fontSize: 11, color: "var(--text-muted)", marginTop: 6 }}>
              Partition Key: <span className="font-mono">{backendInfo?.partition_key || "layer"}</span> · 原生 RRFRanker(k=60)
            </div>
          </div>
        </TiltCard3D>

        <TiltCard3D>
          <div style={{ padding: 18 }}>
            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 6,
                color: "var(--text-secondary)",
                fontSize: 12.5,
              }}
            >
              <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <Cpu size={15} color="#34d399" />
                独立 Embedding 服务
              </span>
              {emb && (
                <span
                  className={`badge font-mono ${
                    emb.remote_enabled ? "badge-cyan" : "badge-amber"
                  }`}
                >
                  {emb.dim}d
                </span>
              )}
            </div>
            <div
              className="font-mono"
              style={{ fontSize: 14.5, fontWeight: 700, marginTop: 10, color: "#6ee7b7" }}
            >
              {emb?.model || "BAAI/bge-m3"}
            </div>
            <div style={{ fontSize: 11.5, color: "var(--text-secondary)", marginTop: 4 }}>
              {emb
                ? emb.remote_enabled
                  ? `远端 OpenAI 兼容 · 缓存命中 ${emb.cache_hits}`
                  : `离线 L2 归一化兜底 · 缓存 ${emb.cache_size}`
                : "解耦向量计算与存储"}
            </div>
          </div>
        </TiltCard3D>

        <TiltCard3D>
          <div style={{ padding: 18 }}>
            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: 6,
                color: "var(--text-secondary)",
                fontSize: 12.5,
              }}
            >
              <Sparkles size={15} color="#fbbf24" />
              分层 RAG 检索流水线
            </div>
            <div style={{ fontSize: 13.5, fontWeight: 600, marginTop: 10, lineHeight: 1.45 }}>
              Query Rewrite → Dense + BM25 → RRF → LLM Rerank
            </div>
            <div
              className="font-mono"
              style={{ fontSize: 11, color: "var(--text-muted)", marginTop: 6 }}
            >
              POST /search (支持 layer / subject)
            </div>
          </div>
        </TiltCard3D>
      </div>

      {/* 4 Education Knowledge Layers Distribution */}
      <div className="glass-panel" style={{ padding: 16 }}>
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
            <Layers size={16} color="#38bdf8" />
            <span className="font-display" style={{ fontSize: 15, fontWeight: 600 }}>
              4 大教育知识层 Partition Key 分布（点击卡片可按层过滤检索）
            </span>
          </div>
          {searchLayer !== "all" && (
            <button
              type="button"
              className="btn-ghost"
              style={{ padding: "4px 10px", fontSize: 11.5 }}
              onClick={() => setSearchLayer("all")}
            >
              清除层过滤（当前: {searchLayer}）
            </button>
          )}
        </div>

        <div className="cards-grid-4">
          {LAYER_META.map((layer) => {
            const count = layerStats[layer.key] ?? 0;
            const active = searchLayer === layer.key;
            return (
              <button
                key={layer.key}
                type="button"
                className="glass-subcard"
                onClick={() =>
                  setSearchLayer(active ? "all" : layer.key)
                }
                style={{
                  padding: "12px 14px",
                  textAlign: "left",
                  cursor: "pointer",
                  borderColor: active ? layer.color : undefined,
                  boxShadow: active ? `0 0 18px ${layer.color}33` : undefined,
                  transition: "all 0.18s ease",
                }}
              >
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    gap: 8,
                  }}
                >
                  <span style={{ fontWeight: 600, fontSize: 13.5, color: "var(--text-primary)" }}>
                    {layer.label}
                  </span>
                  <span className={`badge font-mono ${layer.badgeClass}`}>
                    {count} 片段
                  </span>
                </div>
                <div
                  className="font-mono"
                  style={{ fontSize: 11, color: layer.color, marginTop: 4 }}
                >
                  layer=&quot;{layer.key}&quot;
                </div>
                <div
                  style={{
                    fontSize: 11.5,
                    color: "var(--text-secondary)",
                    marginTop: 5,
                    lineHeight: 1.4,
                  }}
                >
                  {layer.desc}
                </div>
                <div
                  style={{
                    height: 4,
                    borderRadius: 99,
                    background: "rgba(148,163,184,0.16)",
                    marginTop: 9,
                    overflow: "hidden",
                  }}
                >
                  <div
                    style={{
                      width: `${Math.min(100, (count / maxLayerCount) * 100)}%`,
                      height: "100%",
                      background: layer.color,
                    }}
                  />
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {statusMsg && (
        <div
          className="glass-panel"
          style={{
            padding: "10px 16px",
            borderColor: "rgba(52,211,153,0.45)",
            color: "#6ee7b7",
            fontSize: 13,
          }}
        >
          {statusMsg}
        </div>
      )}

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
          {errorMsg}（可切换右上角「离线 3D 演示」预览完整检索链路）
        </div>
      )}

      <div className="cards-grid-2">
        {/* Search Lab */}
        <div
          className="glass-panel"
          style={{
            padding: 20,
            display: "flex",
            flexDirection: "column",
            gap: 14,
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <Search size={18} color="#38bdf8" />
            <h3 className="font-display" style={{ margin: 0, fontSize: 17 }}>
              混合召回 & Query Rewrite 实验室
            </h3>
          </div>

          {/* Quick Education Queries */}
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
            {QUICK_QUERIES.map((item) => (
              <button
                key={item.label}
                type="button"
                className="btn-ghost"
                style={{ padding: "4px 10px", fontSize: 11.5 }}
                onClick={() => {
                  setQuery(item.query);
                  setSearchLayer(item.layer);
                  executeSearch(item.query, item.layer, searchSubject);
                }}
                disabled={searching}
              >
                {item.label}
              </button>
            ))}
          </div>

          <form
            onSubmit={handleSearch}
            style={{ display: "flex", flexDirection: "column", gap: 10 }}
          >
            <div style={{ display: "flex", gap: 8 }}>
              <input
                className="input-glass"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="输入教育口语提问，体验 Query Rewrite + Dense/BM25 + RRF..."
              />
              <button type="submit" className="btn-primary" disabled={searching}>
                <Search size={15} />
                {searching ? "检索中" : "混合检索"}
              </button>
            </div>

            <div
              style={{
                display: "grid",
                gridTemplateColumns: "1.2fr 1fr 82px",
                gap: 8,
              }}
            >
              <select
                className="input-glass"
                value={searchLayer}
                onChange={(e) => setSearchLayer(e.target.value)}
                title="按知识层分区过滤"
              >
                <option value="all">全部知识层（自动跨层兜底）</option>
                {LAYER_META.map((m) => (
                  <option key={m.key} value={m.key}>
                    {m.label} ({m.key})
                  </option>
                ))}
              </select>

              <select
                className="input-glass"
                value={searchSubject}
                onChange={(e) => setSearchSubject(e.target.value)}
                title="按学科标量过滤"
              >
                {SUBJECT_PRESETS.map((s) => (
                  <option key={s} value={s}>
                    学科：{s}
                  </option>
                ))}
              </select>

              <input
                type="number"
                min={1}
                max={20}
                className="input-glass font-mono"
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value) || 5)}
                title="Top-K 返回条数"
              />
            </div>
          </form>

          {searchRes && (
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              {/* Query Rewrite Display */}
              {searchRes.rewritten_queries &&
                searchRes.rewritten_queries.length > 0 && (
                  <div className="glass-subcard" style={{ padding: "10px 12px" }}>
                    <div
                      style={{
                        fontSize: 11.5,
                        color: "var(--text-muted)",
                        marginBottom: 6,
                      }}
                    >
                      教育口语化 Query Rewrite 扩写子查询：
                    </div>
                    <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                      {searchRes.rewritten_queries.map((rq, idx) => (
                        <span
                          key={`${rq}-${idx}`}
                          className="badge badge-indigo"
                          style={{ whiteSpace: "normal", textAlign: "left" }}
                        >
                          Q{idx + 1}: {rq}
                        </span>
                      ))}
                    </div>
                  </div>
                )}

              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 8,
                  flexWrap: "wrap",
                }}
              >
                <span style={{ fontSize: 12.5, color: "var(--text-secondary)" }}>
                  命中 {searchRes.results?.length || 0} 条片段 · 分区：
                  <span className="font-mono" style={{ color: "#7dd3fc" }}>
                    {searchRes.layer || "all"}
                  </span>
                </span>
                <span
                  className={`badge ${
                    searchRes.reranked ? "badge-emerald" : "badge-indigo"
                  }`}
                >
                  {searchRes.reranked
                    ? "Dense + BM25 + RRF + LLM Rerank"
                    : "Dense + BM25 RRF 混合召回"}
                </span>
              </div>

              {(searchRes.results || []).map((hit, idx) => (
                <TiltCard3D key={`${hit.title || idx}-${idx}`} intensity={4}>
                  <div style={{ padding: 14 }}>
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        gap: 8,
                        flexWrap: "wrap",
                      }}
                    >
                      <span style={{ fontWeight: 600, fontSize: 14 }}>
                        {hit.title || `教育片段 #${idx + 1}`}
                      </span>
                      <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                        {hit.layer && (
                          <span className="badge badge-violet font-mono">
                            {hit.layer}
                          </span>
                        )}
                        {hit.subject && (
                          <span className="badge badge-amber">{hit.subject}</span>
                        )}
                        {typeof hit.score === "number" && (
                          <span className="badge badge-cyan font-mono">
                            score: {hit.score.toFixed(3)}
                          </span>
                        )}
                      </div>
                    </div>
                    <p
                      style={{
                        margin: "8px 0 0",
                        fontSize: 13,
                        color: "var(--text-secondary)",
                        lineHeight: 1.62,
                      }}
                    >
                      {hit.content}
                    </p>
                    {(hit.recall_paths?.length || hit.rrf_score !== undefined) && (
                      <div
                        style={{
                          display: "flex",
                          gap: 6,
                          marginTop: 8,
                          flexWrap: "wrap",
                          alignItems: "center",
                        }}
                      >
                        {hit.recall_paths?.map((p) => (
                          <span key={p} className="badge badge-emerald font-mono">
                            {p}
                          </span>
                        ))}
                        {typeof hit.rrf_score === "number" && (
                          <span
                            className="font-mono"
                            style={{ fontSize: 11, color: "var(--text-muted)" }}
                          >
                            RRF: {hit.rrf_score.toFixed(4)}
                          </span>
                        )}
                      </div>
                    )}
                  </div>
                </TiltCard3D>
              ))}
            </div>
          )}
        </div>

        {/* Add & Upload Layered Education Docs */}
        <div
          className="glass-panel"
          style={{
            padding: 20,
            display: "flex",
            flexDirection: "column",
            gap: 16,
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <PlusCircle size={18} color="#34d399" />
            <h3 className="font-display" style={{ margin: 0, fontSize: 17 }}>
              分层教育文档入库（Milvus 2.5+）
            </h3>
          </div>

          <form
            onSubmit={handleAddDoc}
            style={{ display: "flex", flexDirection: "column", gap: 10 }}
          >
            <div
              style={{
                display: "grid",
                gridTemplateColumns: "1fr 1fr",
                gap: 8,
              }}
            >
              <div>
                <div
                  style={{
                    fontSize: 11.5,
                    color: "var(--text-muted)",
                    marginBottom: 4,
                  }}
                >
                  目标知识层 (Partition Key)
                </div>
                <select
                  className="input-glass"
                  value={docLayer}
                  onChange={(e) =>
                    setDocLayer(e.target.value as KnowledgeLayerKey)
                  }
                >
                  {LAYER_META.map((m) => (
                    <option key={m.key} value={m.key}>
                      {LAYER_LABEL_MAP[m.key]}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <div
                  style={{
                    fontSize: 11.5,
                    color: "var(--text-muted)",
                    marginBottom: 4,
                  }}
                >
                  所属学科 (subject)
                </div>
                <input
                  className="input-glass"
                  value={docSubject}
                  onChange={(e) => setDocSubject(e.target.value)}
                  placeholder="例如：高等数学 / 数据结构与算法"
                />
              </div>
            </div>

            <input
              className="input-glass"
              value={docTitle}
              onChange={(e) => setDocTitle(e.target.value)}
              placeholder="文档标题（例如：拉格朗日中值定理与柯西中值定理对比）"
            />
            <textarea
              className="input-glass"
              rows={6}
              value={docContent}
              onChange={(e) => setDocContent(e.target.value)}
              placeholder="输入教材知识点、苏格拉底例题、考纲分值或课程介绍；后端自动按 500 字切片，通过 BAAI/bge-m3 生成稠密向量，同时由 Milvus 2.5+ BM25 Function 自动生成稀疏向量并写入对应 Partition..."
              style={{ resize: "vertical" }}
            />
            <button
              type="submit"
              className="btn-primary"
              disabled={saving || !docTitle.trim() || !docContent.trim()}
            >
              <PlusCircle size={15} />
              写入分层知识库 (POST /knowledge/add)
            </button>
          </form>

          <div
            className="glass-subcard"
            style={{
              padding: 16,
              borderStyle: "dashed",
              borderColor: "rgba(56,189,248,0.4)",
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
              gap: 8,
              textAlign: "center",
            }}
          >
            <FileUp size={22} color="#38bdf8" />
            <div style={{ fontSize: 13.5, fontWeight: 500 }}>
              批量上传教育文档 (POST /knowledge/upload)
            </div>
            <div style={{ fontSize: 12, color: "var(--text-muted)" }}>
              支持 .txt / .md / .json（10MB 以内），将默认归入上方所选分区「
              <span className="font-mono" style={{ color: "#7dd3fc" }}>
                {docLayer}
              </span>
              」与学科「{docSubject || "通用"}」
            </div>
            <label className="btn-ghost" style={{ marginTop: 4, opacity: saving ? 0.6 : 1 }}>
              {saving ? "导入中..." : "选择文件导入 Milvus"}
              <input
                type="file"
                accept=".txt,.md,.json"
                disabled={saving}
                style={{ display: "none" }}
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  e.target.value = "";
                  handleUpload(file);
                }}
              />
            </label>
          </div>
        </div>
      </div>
    </div>
  );
}
