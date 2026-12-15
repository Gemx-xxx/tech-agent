import { useEffect, useState } from "react";
import { Database, FileUp, PlusCircle, Search, Sparkles } from "lucide-react";
import { echoMindApi } from "../api/client";
import { MOCK_SEARCH } from "../api/mockData";
import { TiltCard3D } from "../components/TiltCard3D";
import type { SearchResponse } from "../types/echomind";

interface KnowledgeLabPageProps {
  apiBase: string;
  demoMode: boolean;
}

export function KnowledgeLabPage({ apiBase, demoMode }: KnowledgeLabPageProps) {
  const [totalChunks, setTotalChunks] = useState<number>(demoMode ? 128 : 0);
  const [query, setQuery] = useState("退款与 401 登录异常");
  const [topK, setTopK] = useState(5);
  const [searching, setSearching] = useState(false);
  const [searchRes, setSearchRes] = useState<SearchResponse | null>(null);

  const [docTitle, setDocTitle] = useState("");
  const [docContent, setDocContent] = useState("");
  const [saving, setSaving] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  const loadStats = async () => {
    if (demoMode) {
      setTotalChunks(128);
      return;
    }
    try {
      const res = await echoMindApi.getKnowledgeStats(apiBase);
      setTotalChunks(res.total_chunks);
    } catch {
      // ignore if offline
    }
  };

  useEffect(() => {
    loadStats();
  }, [apiBase, demoMode]);

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    setSearching(true);
    setStatusMsg(null);
    try {
      if (demoMode) {
        await new Promise((r) => setTimeout(r, 380));
        setSearchRes({ ...MOCK_SEARCH, query });
      } else {
        const res = await echoMindApi.searchKnowledge(apiBase, query.trim(), topK);
        setSearchRes(res);
      }
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : "检索失败");
    } finally {
      setSearching(false);
    }
  };

  const handleAddDoc = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!docTitle.trim() || !docContent.trim()) return;
    setSaving(true);
    setStatusMsg(null);
    try {
      if (demoMode) {
        setTotalChunks((c) => c + 2);
        setStatusMsg(`演示模式：已模拟切片并导入「${docTitle}」`);
      } else {
        const res = await echoMindApi.addKnowledge(apiBase, [
          { title: docTitle.trim(), content: docContent.trim() },
        ]);
        setTotalChunks(res.total_chunks);
        setStatusMsg(res.message);
      }
      setDocTitle("");
      setDocContent("");
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : "导入失败");
    } finally {
      setSaving(false);
    }
  };

  const handleUpload = async (file: File | undefined) => {
    if (!file) return;
    setSaving(true);
    setStatusMsg(null);
    try {
      if (demoMode) {
        setTotalChunks((c) => c + 4);
        setStatusMsg(`演示模式：已模拟上传文件 ${file.name}`);
      } else {
        const res = await echoMindApi.uploadKnowledge(apiBase, file);
        setTotalChunks(res.total_chunks);
        setStatusMsg(res.message);
      }
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : "上传失败");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      {/* KPI Header */}
      <div className="cards-grid-4">
        <TiltCard3D>
          <div style={{ padding: 18 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8, color: "var(--text-secondary)", fontSize: 13 }}>
              <Database size={16} color="#38bdf8" />
              ChromaDB 知识片段总数
            </div>
            <div className="font-mono" style={{ fontSize: 30, fontWeight: 700, marginTop: 8, color: "#7dd3fc" }}>
              {totalChunks}
            </div>
            <div style={{ fontSize: 11.5, color: "var(--text-muted)", marginTop: 4 }}>
              GET /knowledge/stats
            </div>
          </div>
        </TiltCard3D>

        <TiltCard3D>
          <div style={{ padding: 18 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8, color: "var(--text-secondary)", fontSize: 13 }}>
              <Sparkles size={16} color="#c084fc" />
              RAG 检索流水线
            </div>
            <div style={{ fontSize: 14, fontWeight: 600, marginTop: 10 }}>
              查询改写 → 并行召回 → 重排 Top-K
            </div>
            <div style={{ fontSize: 11.5, color: "var(--text-muted)", marginTop: 6 }}>
              POST /search
            </div>
          </div>
        </TiltCard3D>
      </div>

      {statusMsg && (
        <div className="glass-panel" style={{ padding: "10px 16px", borderColor: "rgba(52,211,153,0.45)", color: "#6ee7b7", fontSize: 13 }}>
          {statusMsg}
        </div>
      )}

      <div className="cards-grid-2">
        {/* Search Lab */}
        <div className="glass-panel" style={{ padding: 20, display: "flex", flexDirection: "column", gap: 14 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <Search size={18} color="#38bdf8" />
            <h2 className="font-display" style={{ margin: 0, fontSize: 17 }}>
              语义检索 & 重排实验室
            </h2>
          </div>

          <form onSubmit={handleSearch} style={{ display: "flex", gap: 10 }}>
            <input
              className="input-glass"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="输入要检索的知识库问题..."
            />
            <input
              type="number"
              min={1}
              max={20}
              className="input-glass font-mono"
              style={{ width: 74 }}
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value) || 5)}
              title="top_k"
            />
            <button type="submit" className="btn-primary" disabled={searching}>
              <Search size={15} />
              {searching ? "检索中" : "检索"}
            </button>
          </form>

          {searchRes && (
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
                <span style={{ fontSize: 12.5, color: "var(--text-secondary)" }}>
                  命中 {searchRes.results?.length || 0} 条文档片段
                </span>
                <span className={`badge ${searchRes.reranked ? "badge-emerald" : "badge-indigo"}`}>
                  {searchRes.reranked ? "已重排 (Reranked)" : "基础向量召回"}
                </span>
              </div>

              {(searchRes.results || []).map((hit, idx) => (
                <TiltCard3D key={`${hit.title || idx}-${idx}`} intensity={5}>
                  <div style={{ padding: 14 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                      <span style={{ fontWeight: 600, fontSize: 14 }}>{hit.title || `片段 #${idx + 1}`}</span>
                      {typeof hit.score === "number" && (
                        <span className="badge badge-cyan font-mono">
                          score: {hit.score.toFixed(3)}
                        </span>
                      )}
                    </div>
                    <p style={{ margin: "8px 0 0", fontSize: 13, color: "var(--text-secondary)", lineHeight: 1.6 }}>
                      {hit.content}
                    </p>
                  </div>
                </TiltCard3D>
              ))}
            </div>
          )}
        </div>

        {/* Add & Upload Docs */}
        <div className="glass-panel" style={{ padding: 20, display: "flex", flexDirection: "column", gap: 16 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <PlusCircle size={18} color="#34d399" />
            <h2 className="font-display" style={{ margin: 0, fontSize: 17 }}>
              知识文档切片导入
            </h2>
          </div>

          <form onSubmit={handleAddDoc} style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <input
              className="input-glass"
              value={docTitle}
              onChange={(e) => setDocTitle(e.target.value)}
              placeholder="文档标题（例如：7天无理由退款说明）"
            />
            <textarea
              className="input-glass"
              rows={5}
              value={docContent}
              onChange={(e) => setDocContent(e.target.value)}
              placeholder="输入正文内容，后端会自动按 500 字切片并向量化存入 ChromaDB..."
              style={{ resize: "vertical" }}
            />
            <button type="submit" className="btn-primary" disabled={saving || !docTitle.trim() || !docContent.trim()}>
              <PlusCircle size={15} />
              添加到知识库 (POST /knowledge/add)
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
              批量上传文件 (POST /knowledge/upload)
            </div>
            <div style={{ fontSize: 12, color: "var(--text-muted)" }}>
              支持 .txt / .md / .json（10MB 以内）
            </div>
            <label className="btn-ghost" style={{ marginTop: 4 }}>
              选择文件导入
              <input
                type="file"
                accept=".txt,.md,.json"
                style={{ display: "none" }}
                onChange={(e) => handleUpload(e.target.files?.[0])}
              />
            </label>
          </div>
        </div>
      </div>
    </div>
  );
}
