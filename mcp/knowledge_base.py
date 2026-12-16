"""
知路教育辅导平台 —— 分层 ChromaDB RAG 知识库与多路混合召回

核心特性：
  1. 分层知识库（Layered Knowledge Base）：
     - textbook       教材核心知识点与原理库
     - homework_bank  典型作业题型、启发提示与高频错因库
     - exam_guide     考纲说明、题型分值与备考策略库
     - course_catalog 体系化课程目录与学习路径库
  2. 多路召回 + RRF 融合（Multi-path Recall + Reciprocal Rank Fusion）：
     - 路径 1：ChromaDB 向量语义检索（支持按 layer / subject 过滤及全局兜底）
     - 路径 2：词法/关键词匹配召回（精准命中专有名词、公式名、考试编号如 408 / CET-6 / TCP）
     - 通过 RRF 融合排序后送入 MCPToolManager 的 LLM Rerank。
"""
import asyncio
import hashlib
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import chromadb

logger = logging.getLogger(__name__)

VALID_LAYERS = ("textbook", "homework_bank", "exam_guide", "course_catalog")


class KnowledgeBase:
    """基于 ChromaDB 的教育分层 RAG 知识库（支持多路混合召回）。"""

    COLLECTION_PREFIX = "zhilu_kb_"
    DEFAULT_LAYER = "textbook"

    def __init__(
        self,
        chroma_host: str = "localhost",
        chroma_port: int = 8000,
        chroma_path: str = "./data/chroma",
    ):
        self._use_server = False
        try:
            self._client = chromadb.HttpClient(
                host=chroma_host,
                port=chroma_port,
                settings=chromadb.Settings(anonymized_telemetry=False),
            )
            self._client.heartbeat()
            self._use_server = True
            logger.info(f"分层知识库 ChromaDB 已连接: {chroma_host}:{chroma_port}")
        except Exception:
            logger.info(f"分层知识库 ChromaDB 服务不可用，使用本地模式: {chroma_path}")
            self._client = chromadb.PersistentClient(
                path=chroma_path,
                settings=chromadb.Settings(anonymized_telemetry=False),
            )

        # 为四大教育知识层分别创建独立 Collection（物理分层隔离）
        self._collections: Dict[str, Any] = {
            layer: self._client.get_or_create_collection(
                name=f"{self.COLLECTION_PREFIX}{layer}",
                metadata={"description": f"知路教育分层知识库 - {layer}"},
            )
            for layer in VALID_LAYERS
        }
        # 保留主引用以兼容旧调用
        self._collection = self._collections[self.DEFAULT_LAYER]
        # 轻量级内存词法索引，支撑多路召回中的关键词/术语匹配路径
        self._lexical_docs: List[Dict[str, Any]] = []

        if self.doc_count == 0:
            self._load_default_docs()
        else:
            self._rebuild_lexical_index()

    # ── 文档管理 ──────────────────────────────────────────────────────────────

    def add_documents(self, documents: List[Dict[str, Any]]) -> int:
        """
        批量导入文档到对应知识层。

        documents 格式:
          [{"title": "...", "content": "...", "layer": "textbook", "subject": "高等数学"}, ...]
        """
        grouped: Dict[str, Tuple[List[str], List[str], List[Dict[str, Any]]]] = {}
        total_added = 0

        for doc in documents:
            title = str(doc.get("title", "")).strip()
            content = str(doc.get("content", "")).strip()
            layer = self._normalize_layer(doc.get("layer"))
            subject = str(doc.get("subject", "通用")).strip() or "通用"
            chunks = self._chunk_text(content, chunk_size=500)

            ids, docs, metas = grouped.setdefault(layer, ([], [], []))
            for i, chunk in enumerate(chunks):
                doc_id = hashlib.md5(f"{layer}_{title}_{i}_{chunk[:60]}".encode("utf-8")).hexdigest()
                meta = {
                    "title": title,
                    "layer": layer,
                    "subject": subject,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                }
                ids.append(doc_id)
                docs.append(chunk)
                metas.append(meta)
                self._lexical_docs.append({
                    "id": doc_id,
                    "title": title,
                    "content": chunk,
                    "layer": layer,
                    "subject": subject,
                    "chunk": i,
                })
                total_added += 1

        for layer, (ids, docs, metas) in grouped.items():
            if ids:
                self._collections[layer].upsert(ids=ids, documents=docs, metadatas=metas)
                logger.info(f"分层知识库 [{layer}] 导入 {len(ids)} 个文档片段")

        return total_added

    async def add_documents_async(self, documents: List[Dict[str, Any]]) -> int:
        return await asyncio.to_thread(self.add_documents, documents)

    def search(
        self,
        query: str,
        top_k: int = 5,
        layer: Optional[str] = None,
        subject: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        多路混合召回（ChromaDB 向量召回 + 词法关键词召回 + RRF 融合）。

        支持按 layer（textbook/homework_bank/exam_guide/course_catalog）与 subject 过滤；
        若单层召回不足则自动补充跨层召回。
        """
        query = (query or "").strip()
        if not query:
            return []

        target_layers = (
            [self._normalize_layer(layer)]
            if layer and layer in VALID_LAYERS
            else list(VALID_LAYERS)
        )

        # 路 1：ChromaDB 向量召回
        vector_hits = self._vector_recall(query, target_layers, subject=subject, limit=max(top_k * 2, 8))
        if len(vector_hits) < top_k and layer in VALID_LAYERS:
            # 指定分层不足时，跨层补充召回避免漏召
            other_layers = [l for l in VALID_LAYERS if l not in target_layers]
            vector_hits.extend(self._vector_recall(query, other_layers, subject=None, limit=top_k))

        # 路 2：词法/术语匹配召回
        lexical_hits = self._lexical_recall(
            query,
            target_layers=target_layers if layer in VALID_LAYERS else None,
            subject=subject,
            limit=max(top_k * 2, 8),
        )

        # RRF（Reciprocal Rank Fusion）融合
        fused = self._rrf_fuse(vector_hits, lexical_hits, top_k=top_k)
        return fused

    async def search_async(
        self,
        query: str,
        top_k: int = 5,
        layer: Optional[str] = None,
        subject: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        return await asyncio.to_thread(self.search, query, top_k, layer, subject)

    @property
    def doc_count(self) -> int:
        return sum(col.count() for col in self._collections.values())

    async def doc_count_async(self) -> int:
        return await asyncio.to_thread(lambda: self.doc_count)

    def layer_stats(self) -> Dict[str, int]:
        return {layer: col.count() for layer, col in self._collections.items()}

    async def layer_stats_async(self) -> Dict[str, int]:
        return await asyncio.to_thread(self.layer_stats)

    # ── MCP 工具 handler ─────────────────────────────────────────────────────

    async def search_handler(self, params: Dict[str, Any], context: Any) -> List[Dict[str, Any]]:
        query = str(params.get("query", "")).strip()
        top_k = int(params.get("top_k", 5) or 5)
        layer = params.get("layer")
        subject = params.get("subject")
        return await self.search_async(query, top_k=top_k, layer=layer, subject=subject)

    # ── 多路召回内部实现 ──────────────────────────────────────────────────────

    def _vector_recall(
        self,
        query: str,
        layers: List[str],
        subject: Optional[str],
        limit: int,
    ) -> List[Dict[str, Any]]:
        candidates: List[Dict[str, Any]] = []
        for layer_name in layers:
            col = self._collections.get(layer_name)
            if col is None:
                continue
            count = col.count()
            if count == 0:
                continue
            n_results = min(limit, count)
            query_kwargs: Dict[str, Any] = {
                "query_texts": [query],
                "n_results": n_results,
            }
            if subject:
                query_kwargs["where"] = {"subject": subject}
            try:
                results = col.query(**query_kwargs)
            except Exception:
                # 若按 subject 过滤无匹配或底层报错，退回无过滤查询
                results = col.query(query_texts=[query], n_results=n_results)

            docs = (results.get("documents") or [[]])[0]
            metas = (results.get("metadatas") or [[]])[0]
            dists = (results.get("distances") or [[]])[0]
            for doc, meta, dist in zip(docs, metas, dists):
                candidates.append({
                    "title": meta.get("title", ""),
                    "content": doc,
                    "layer": meta.get("layer", layer_name),
                    "subject": meta.get("subject", "通用"),
                    "score": round(max(0.0, 1.0 - float(dist)), 4),
                    "chunk": meta.get("chunk_index", 0),
                    "recall_path": "vector",
                })
        candidates.sort(key=lambda x: x["score"], reverse=True)
        return candidates[:limit]

    def _lexical_recall(
        self,
        query: str,
        target_layers: Optional[List[str]] = None,
        subject: Optional[str] = None,
        limit: int = 8,
    ) -> List[Dict[str, Any]]:
        tokens = self._tokenize(query)
        if not tokens:
            return []

        scored: List[Tuple[float, Dict[str, Any]]] = []
        for item in self._lexical_docs:
            if target_layers and item["layer"] not in target_layers:
                continue
            if subject and subject != item["subject"] and subject not in item["title"]:
                continue
            title_l = item["title"].lower()
            content_l = item["content"].lower()
            hit_score = 0.0
            for tok in tokens:
                if tok in title_l:
                    hit_score += 2.5
                if tok in content_l:
                    hit_score += 1.0
            if hit_score > 0:
                norm_score = round(min(1.0, hit_score / (len(tokens) * 2.5)), 4)
                scored.append((
                    hit_score,
                    {
                        "title": item["title"],
                        "content": item["content"],
                        "layer": item["layer"],
                        "subject": item["subject"],
                        "score": norm_score,
                        "chunk": item["chunk"],
                        "recall_path": "lexical",
                    },
                ))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [entry for _, entry in scored[:limit]]

    @staticmethod
    def _rrf_fuse(
        vector_hits: List[Dict[str, Any]],
        lexical_hits: List[Dict[str, Any]],
        top_k: int,
        rrf_k: int = 60,
    ) -> List[Dict[str, Any]]:
        """Reciprocal Rank Fusion：融合向量语义召回与词法精准召回。"""
        merged: Dict[str, Dict[str, Any]] = {}
        rrf_scores: Dict[str, float] = {}
        paths: Dict[str, List[str]] = {}

        def _doc_key(item: Dict[str, Any]) -> str:
            return hashlib.md5(f"{item.get('layer')}|{item.get('title')}|{item.get('content', '')[:80]}".encode("utf-8")).hexdigest()

        for rank, item in enumerate(vector_hits, start=1):
            key = _doc_key(item)
            merged.setdefault(key, dict(item))
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
            paths.setdefault(key, []).append("vector")

        for rank, item in enumerate(lexical_hits, start=1):
            key = _doc_key(item)
            merged.setdefault(key, dict(item))
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
            paths.setdefault(key, []).append("lexical")

        ordered_keys = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]  # type: ignore
        results: List[Dict[str, Any]] = []
        for key in ordered_keys:
            entry = merged[key]
            unique_paths = list(dict.fromkeys(paths[key]))
            entry["recall_paths"] = unique_paths
            entry["rrf_score"] = round(rrf_scores[key], 5)
            entry.pop("recall_path", None)
            results.append(entry)
        return results

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        lowered = text.lower().strip()
        words = re.findall(r"[a-z0-9\-_+]+", lowered)
        chinese_chunks = re.findall(r"[\u4e00-\u9fff]{2,}", lowered)
        bigrams: List[str] = []
        for chunk in chinese_chunks:
            bigrams.append(chunk)
            for i in range(len(chunk) - 1):
                bigrams.append(chunk[i:i + 2])
        return list(dict.fromkeys(words + bigrams))

    def _rebuild_lexical_index(self) -> None:
        self._lexical_docs = []
        for layer, col in self._collections.items():
            try:
                raw = col.get()
                ids = raw.get("ids") or []
                docs = raw.get("documents") or []
                metas = raw.get("metadatas") or []
                for doc_id, doc, meta in zip(ids, docs, metas):
                    meta = meta or {}
                    self._lexical_docs.append({
                        "id": doc_id,
                        "title": meta.get("title", ""),
                        "content": doc,
                        "layer": meta.get("layer", layer),
                        "subject": meta.get("subject", "通用"),
                        "chunk": meta.get("chunk_index", 0),
                    })
            except Exception as ex:
                logger.warning(f"重建词法索引失败 [{layer}]: {ex}")

    @classmethod
    def _normalize_layer(cls, layer: Optional[str]) -> str:
        if layer and str(layer).strip() in VALID_LAYERS:
            return str(layer).strip()
        return cls.DEFAULT_LAYER

    def _chunk_text(self, text: str, chunk_size: int = 500) -> List[str]:
        if len(text) <= chunk_size:
            return [text] if text.strip() else []

        chunks = []
        current = ""
        sentences = text.replace("\n", "。").split("。")
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if len(current) + len(sent) + 1 > chunk_size:
                if current:
                    chunks.append(current)
                current = sent
            else:
                current = f"{current}。{sent}" if current else sent

        if current:
            chunks.append(current)
        return chunks

    def _load_default_docs(self) -> None:
        """导入默认教育分层知识库文档（覆盖四大知识层）。"""
        default_docs = [
            # ── 1. textbook 教材核心知识点层 ────────────────────────────────
            {
                "layer": "textbook",
                "subject": "高等数学",
                "title": "导数的几何意义与极值判定",
                "content": (
                    "导数反映函数在某一点的瞬时变化率，几何意义是曲线 y=f(x) 在点 (x0, f(x0)) 处切线的斜率。"
                    "若函数在 x0 处可导，则必连续；但连续不一定可导（如 y=|x| 在 x=0 处）。"
                    "极值判定第一步找驻点（f'(x)=0）和不可导点；第一充分条件看导数在左右两侧是否变号；"
                    "第二充分条件：当 f'(x0)=0 且 f''(x0)<0 时取极大值，f''(x0)>0 时取极小值。"
                    "易错点：驻点不一定是极值点（例如 y=x^3 在 x=0 处）。"
                ),
            },
            {
                "layer": "textbook",
                "subject": "高等数学",
                "title": "分部积分与定积分换元法",
                "content": (
                    "分部积分公式：∫u dv = uv - ∫v du，源于乘积求导法则 (uv)' = u'v + uv'。"
                    "选取 u 的常用优先级口诀「反对幂指三」（反三角、对数、幂函数、指数、三角函数）。"
                    "定积分第一类换元（凑微分）与第二类换元必须遵守「换元必换限」，即同步更新积分上下限，"
                    "否则容易在回代变量时出现符号或区间错误。"
                ),
            },
            {
                "layer": "textbook",
                "subject": "线性代数",
                "title": "特征值、特征向量与矩阵相似对角化",
                "content": (
                    "设 A 为 n 阶方阵，若存在数 λ 和非零向量 α 使得 Aα = λα，则称 λ 为 A 的特征值，α 为对应特征向量。"
                    "几何意义：矩阵 A 对特征向量 α 的线性变换只做伸缩而不改变方向。"
                    "求解步骤：解特征方程 |λE - A| = 0 得特征值，再求齐次方程组 (λE - A)x = 0 的基础解系。"
                    "n 阶矩阵可相似对角化的充要条件是存在 n 个线性无关的特征向量；实对称矩阵必可正交相似对角化。"
                ),
            },
            {
                "layer": "textbook",
                "subject": "数据结构与算法",
                "title": "动态规划核心要素与状态转移方程",
                "content": (
                    "动态规划（DP）适用于具备「最优子结构」和「重叠子问题」的求解场景。"
                    "解题五步法：1. 明确 dp 数组及下标含义；2. 推导状态转移方程；3. 确定初始条件与边界；"
                    "4. 确定遍历顺序（如 0-1 背包一维压缩需逆序遍历容量，完全背包需正序遍历）；5. 举例验证状态表。"
                    "与贪心算法的区别：贪心每步做局部最优且不可回退，DP 保留所有候选子状态以保证全局最优。"
                ),
            },
            {
                "layer": "textbook",
                "subject": "计算机网络",
                "title": "TCP 三次握手与四次挥手详解",
                "content": (
                    "TCP 三次握手用于同步双方初始序列号（ISN）并确认全双工收发能力："
                    "1. 客户端发 SYN=1, seq=x；2. 服务端回 SYN=1, ACK=1, seq=y, ack=x+1；3. 客户端回 ACK=1, seq=x+1, ack=y+1。"
                    "为什么不是两次？防止已失效的历史连接请求突然到达服务端导致资源空占。"
                    "四次挥手因为 TCP 是全双工：主动关闭方发 FIN 后进入 FIN-WAIT-1，被动方先回 ACK（可能仍有数据待发），"
                    "数据发完后再发 FIN，主动方回 ACK 后进入 TIME-WAIT（等待 2MSL）以确保最后一个 ACK 到达并让旧报文消逝。"
                ),
            },
            {
                "layer": "textbook",
                "subject": "操作系统",
                "title": "虚拟内存、分页与页面置换算法",
                "content": (
                    "虚拟内存基于程序执行的局部性原理（时间局部性与空间局部性），允许进程运行在比物理内存更大的逻辑地址空间。"
                    "请求分页通过页表和快表（TLB）完成逻辑地址到物理地址的映射，访问不在内存中的页会触发缺页中断。"
                    "常见页面置换算法：OPT（最佳置换，理论下界）、FIFO（可能出现 Belady 异常）、LRU（最近最久未使用，性能接近 OPT）、Clock（时钟改进算法）。"
                    "注意区分抖动（Thrashing）：分配物理块过少导致频繁换入换出，CPU 利用率骤降。"
                ),
            },
            {
                "layer": "textbook",
                "subject": "物理",
                "title": "牛顿第二定律与电磁感应楞次定律",
                "content": (
                    "牛顿第二定律 F_合 = ma 具有矢量性、瞬时性、同体性和独立性，仅适用于惯性参考系和宏观低速物体。"
                    "受力分析标准步骤：选研究对象 → 画重力/弹力/摩擦力/场力 → 建立正交坐标系分解 → 列方程求解。"
                    "电磁感应中法拉第定律 E = n·ΔΦ/Δt 决定感应电动势大小，楞次定律「增反减同、来拒去留」判断感应电流方向。"
                ),
            },
            # ── 2. homework_bank 作业辅导与错因库 ────────────────────────────
            {
                "layer": "homework_bank",
                "subject": "高等数学",
                "title": "极值与积分作业题高频错因及启发步骤",
                "content": (
                    "常见错因 1：求单调区间和极值时忽略函数定义域（如 ln(x) 需 x>0，分母不为 0）。"
                    "常见错因 2：定积分换元忘记同步修改上下限，或未检查被积函数奇偶性与对称区间。"
                    "启发引导步骤：第一步先标出定义域与已知条件；第二步判断是否可直接套用基本公式或需换元/分部；"
                    "第三步在关键变形前让学生自主尝试列出导数或新变量区间，再核对符号。"
                ),
            },
            {
                "layer": "homework_bank",
                "subject": "数据结构与算法",
                "title": "背包与树形算法作业分步辅导指南",
                "content": (
                    "动态规划作业卡点通常在于状态定义不清或遍历顺序错误。"
                    "引导策略：先用小规模样例（如容量=5、物品=3）手推二维表格，再抽象出 dp[i][j] 的物理意义。"
                    "若学生状态转移少考虑边界（如 j < weight[i]），引导其检查数组越界与初始化值（0 或 -∞）。"
                    "二叉树遍历作业重点区分递归终止条件（root is None）与层序遍历队列长度快照。"
                ),
            },
            # ── 3. exam_guide 考纲与备考指南层 ────────────────────────────────
            {
                "layer": "exam_guide",
                "subject": "计算机",
                "title": "考研计算机 408 考试大纲与分值分布",
                "content": (
                    "全国硕士研究生招生考试计算机学科专业基础（408）满分 150 分，考试时间 180 分钟。"
                    "四门科目分值占比：数据结构 45 分、计算机组成原理 45 分、操作系统 35 分、计算机网络 25 分。"
                    "题型结构：单项选择题 40 题（每题 2 分，共 80 分），综合应用题 7 题（共 70 分，含算法设计题、计组大题、OS 同步互斥/虚拟内存大题、计网路由/TCP大题）。"
                    "备考建议：一轮按数据结构→计组→操作系统→计网顺序打基础，二轮强化刷真题并整理高频大题模板，冲刺阶段每周 2 套全真模拟控制做题节奏。"
                ),
            },
            {
                "layer": "exam_guide",
                "subject": "高等数学",
                "title": "考研数学二考纲结构与冲刺策略",
                "content": (
                    "考研数学二满分 150 分，考查高等数学（约 80%，120 分）和线性代数（约 20%，30 分），不考概率论与数理统计。"
                    "题型分布：选择题 10 题（50 分）、填空题 6 题（30 分）、解答题 6 题（70 分）。"
                    "高频核心考点：极限计算与泰勒展开、中值定理证明、一元/多元微积分与二重积分、微分方程、特征值与二次型。"
                    "60 天冲刺建议：前 30 天按近 15 年真题套卷限时训练并建立错题本，后 30 天聚焦高频计算题与选填提速，目标选填控制在 60 分钟内。"
                ),
            },
            {
                "layer": "exam_guide",
                "subject": "英语",
                "title": "大学英语六级 CET-6 题型分值与备考攻略",
                "content": (
                    "英语六级（CET-6）总分 710 分，425 分及以上为通过线。分值分布：写作 15%（106.5 分，30 分钟）、"
                    "听力 35%（248.5 分，30 分钟）、阅读理解 35%（248.5 分，40 分钟，含选词填空/长篇匹配/仔细阅读）、翻译 15%（106.5 分，30 分钟）。"
                    "提分重点：听力和仔细阅读占比最高（合占 55%+），建议每天精听 1 篇真题短文并总结同义替换词，阅读优先做仔细阅读和长篇匹配，最后处理选词填空。"
                ),
            },
            # ── 4. course_catalog 课程体系与路径层 ────────────────────────────
            {
                "layer": "course_catalog",
                "subject": "数据结构与算法",
                "title": "数据结构与算法零基础到进阶课程体系",
                "content": (
                    "1.《Python/C++ 数据结构零基础入门班》（24学时，适合大一/转专业零基础）：涵盖复杂度分析、链表、栈队列、二叉树与哈希表，配套 60 道基础练习。"
                    "2.《动态规划与图论专项刷题营》（32学时，适合具备基础语法的同学）：系统攻克背包问题、区间DP、最短路径与回溯剪枝，适合蓝桥杯与算法面试。"
                    "3.《考研408全科通关特训营》（120学时，适合考研同学）：覆盖数据结构、计组、OS、计网四科精讲 + 近15年真题逐题拆解。"
                ),
            },
            {
                "layer": "course_catalog",
                "subject": "高等数学",
                "title": "高等数学与考研数学分级课程目录",
                "content": (
                    "1.《高等数学同步精讲与期末救急课》（28学时，适合大一同步/基础薄弱）：聚焦极限、导数、不定积分与定积分核心题型。"
                    "2.《考研数学二基础到强化全程班》（96学时，适合考研一轮/二轮）：高数+线代双科系统梳理，含计算专题训练与中值定理专题。"
                    "3.《考研数学60天真题冲刺提分班》（36学时，适合冲刺阶段）：套卷限时演练、选填秒杀技巧与压轴题得分拆解。"
                ),
            },
            {
                "layer": "course_catalog",
                "subject": "英语",
                "title": "大学英语四六级分层提分课程目录",
                "content": (
                    "1.《CET-6 核心词汇与长难句精讲》（20学时，适合四级擦线/基础薄弱）：每日45分钟搞定高频核心词与语法拆解。"
                    "2.《六级听力与阅读30天轻量刷题营》（24学时，适合每天仅1小时的在读大学生）：聚焦听力同义替换与仔细阅读定位法，附带写作翻译模板。"
                ),
            },
        ]
        self.add_documents(default_docs)
        logger.info(f"已导入默认教育分层知识库: {len(default_docs)} 篇文档")
