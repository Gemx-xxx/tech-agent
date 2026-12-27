"""
知路教育辅导平台 —— 基于 Milvus 2.5+ 的分层混合检索知识库（Dense + BM25 + RRF）

核心架构升级（相比原 ChromaDB 方案）：
  1. 强 Schema 单表统一治理（Collection: zhilu_knowledge_base）：
     - 将原 4 个独立 Collection 合并为 1 个统一 Collection，通过 `layer` 标量字段作为
       Partition Key 实现逻辑分区隔离与高效过滤（textbook / homework_bank / exam_guide / course_catalog）。
  2. 原生多路混合检索（Hybrid Search）：
     - 路 1（稠密语义向量）：由独立 EmbeddingService（如 BAAI/bge-m3, 1024 维）生成，
       采用 HNSW 索引 + COSINE 余弦相似度度量。
     - 路 2（稀疏全文向量）：由 Milvus 2.5+ 内置 BM25 Function 从 `content` 自动分词生成，
       采用 SPARSE_INVERTED_INDEX + BM25 度量，替代原先脆弱的进程内存词法索引。
     - 融合排序：通过 Milvus 原生 RRFRanker(k=60) 融合后送入 MCPToolManager 的 LLM Rerank。
  3. 离线/测试弹性兜底：
     - 当 Milvus 服务未启动（如本地单测或未开启 Docker）时，自动降级为内存混合检索模式，
       保证主链路与自动化测试均可稳定运行。
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from core.embedding import EmbeddingService, cosine_similarity

try:
    from pymilvus import (
        AnnSearchRequest,
        DataType,
        Function,
        FunctionType,
        MilvusClient,
        RRFRanker,
    )
    _PYMILVUS_AVAILABLE = True
except Exception:  # pragma: no cover - 仅在未安装 pymilvus 时触发
    AnnSearchRequest = None  # type: ignore
    DataType = None  # type: ignore
    Function = None  # type: ignore
    FunctionType = None  # type: ignore
    MilvusClient = None  # type: ignore
    RRFRanker = None  # type: ignore
    _PYMILVUS_AVAILABLE = False

logger = logging.getLogger(__name__)

VALID_LAYERS = ("textbook", "homework_bank", "exam_guide", "course_catalog")


def escape_milvus_str(value: str) -> str:
    """转义 Milvus 标量过滤表达式中的引号、反斜杠与控制字符，防止过滤表达式注入或解析报错。"""
    cleaned = str(value).replace("\x00", "").replace("\r", " ").replace("\n", " ")
    return cleaned.replace("\\", "\\\\").replace('"', '\\"')


class KnowledgeBase:
    """基于 Milvus 2.5+ 的教育分层混合检索 RAG 知识库。"""

    DEFAULT_COLLECTION = "zhilu_knowledge_base"
    DEFAULT_LAYER = "textbook"
    OUTPUT_FIELDS = ["id", "title", "content", "layer", "subject", "chunk_index", "total_chunks"]

    def __init__(
        self,
        milvus_uri: Optional[str] = None,
        milvus_token: Optional[str] = None,
        milvus_db: Optional[str] = None,
        collection_name: Optional[str] = None,
        embedding_service: Optional[EmbeddingService] = None,
        milvus_client: Optional[Any] = None,
        load_defaults: bool = True,
    ):
        self.milvus_uri = (
            os.getenv("MILVUS_URI", "http://localhost:19530").strip()
            if milvus_uri is None
            else str(milvus_uri).strip()
        )
        self.milvus_token = (
            os.getenv("MILVUS_TOKEN", "").strip()
            if milvus_token is None
            else str(milvus_token).strip()
        )
        self.milvus_db = (
            os.getenv("MILVUS_DB_NAME", "default").strip()
            if milvus_db is None
            else str(milvus_db).strip()
        )
        self.collection_name = (
            os.getenv("MILVUS_KB_COLLECTION", self.DEFAULT_COLLECTION).strip()
            if collection_name is None
            else str(collection_name).strip()
        )

        self._embedding = embedding_service or EmbeddingService()
        self._client: Optional[Any] = None
        self._use_milvus = False
        self._hybrid_enabled = False

        # 离线降级内存存储（仅在 Milvus 不可达时启用）
        self._memory_docs: Dict[str, Dict[str, Any]] = {}

        if milvus_client is not None:
            self._client = milvus_client
            self._use_milvus = True
            self._ensure_collection()
        else:
            self._connect_milvus()

        if load_defaults and self.doc_count == 0:
            self._load_default_docs()

    # ── Milvus 连接与强 Schema 初始化 ─────────────────────────────────────────

    def _connect_milvus(self) -> None:
        if not _PYMILVUS_AVAILABLE:
            logger.warning("pymilvus 未安装，知识库降级为内存混合检索模式")
            return
        try:
            connect_timeout = float(os.getenv("MILVUS_CONNECT_TIMEOUT_S", "3"))
            kwargs: Dict[str, Any] = {"uri": self.milvus_uri, "timeout": connect_timeout}
            if self.milvus_token:
                kwargs["token"] = self.milvus_token
            if self.milvus_db and self.milvus_db != "default":
                kwargs["db_name"] = self.milvus_db

            client = MilvusClient(**kwargs)
            # 触发轻量连通性检查
            client.list_collections()
            self._client = client
            self._use_milvus = True
            self._ensure_collection()
            logger.info(
                "分层知识库已连接 Milvus: uri=%s, collection=%s, hybrid_bm25=%s, dim=%d",
                self.milvus_uri,
                self.collection_name,
                self._hybrid_enabled,
                self._embedding.dim,
            )
        except Exception as ex:
            logger.warning(
                "Milvus 服务不可用 (%s: %s)，知识库降级为内存混合检索模式",
                self.milvus_uri,
                ex,
            )
            self._client = None
            self._use_milvus = False
            self._hybrid_enabled = False

    def _ensure_collection(self) -> None:
        """
        构建强 Schema + HNSW 稠密索引 + BM25 稀疏倒排索引。
        若目标 Milvus 版本不支持 BM25 Function，自动回退为纯稠密向量 Schema。
        """
        assert self._client is not None
        if self._client.has_collection(self.collection_name):
            self._hybrid_enabled = self._detect_hybrid_support()
            self._safe_load_collection()
            return

        if self._try_create_hybrid_collection():
            self._hybrid_enabled = True
            self._safe_load_collection()
            return

        self._create_dense_only_collection()
        self._hybrid_enabled = False
        self._safe_load_collection()

    def _try_create_hybrid_collection(self) -> bool:
        """创建支持 Dense (HNSW/COSINE) + Sparse (BM25) 原生混合检索的 Collection。"""
        if not _PYMILVUS_AVAILABLE or Function is None or FunctionType is None:
            return False
        assert self._client is not None
        try:
            schema = self._client.create_schema(auto_id=False, enable_dynamic_field=True)
            schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=64)
            schema.add_field("title", DataType.VARCHAR, max_length=256)
            schema.add_field(
                "content",
                DataType.VARCHAR,
                max_length=4096,
                enable_analyzer=True,
                analyzer_params={"type": "chinese"},
            )
            schema.add_field("layer", DataType.VARCHAR, max_length=32, is_partition_key=True)
            schema.add_field("subject", DataType.VARCHAR, max_length=64)
            schema.add_field("chunk_index", DataType.INT64)
            schema.add_field("total_chunks", DataType.INT64)
            schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=self._embedding.dim)
            schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)

            bm25_fn = Function(
                name="content_bm25_emb",
                input_field_names=["content"],
                output_field_names=["sparse_vector"],
                function_type=FunctionType.BM25,
            )
            schema.add_function(bm25_fn)

            index_params = self._client.prepare_index_params()
            index_params.add_index(
                field_name="dense_vector",
                index_type="HNSW",
                metric_type="COSINE",
                params={"M": 16, "efConstruction": 200},
            )
            index_params.add_index(
                field_name="sparse_vector",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="BM25",
            )
            index_params.add_index(field_name="subject", index_type="INVERTED")

            self._client.create_collection(
                collection_name=self.collection_name,
                schema=schema,
                index_params=index_params,
                num_partitions=16,
            )
            logger.info("已创建 Milvus 混合检索 Collection: %s (Dense HNSW + BM25 + Partition Key)", self.collection_name)
            return True
        except Exception as ex:
            logger.warning("创建 Milvus BM25 混合检索表失败，回退为稠密向量表: %s", ex)
            return False

    def _create_dense_only_collection(self) -> None:
        """降级创建稠密向量 Collection（兼容低版本 Milvus）。"""
        assert self._client is not None
        schema = self._client.create_schema(auto_id=False, enable_dynamic_field=True)
        schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=64)
        schema.add_field("title", DataType.VARCHAR, max_length=256)
        schema.add_field("content", DataType.VARCHAR, max_length=4096)
        schema.add_field("layer", DataType.VARCHAR, max_length=32, is_partition_key=True)
        schema.add_field("subject", DataType.VARCHAR, max_length=64)
        schema.add_field("chunk_index", DataType.INT64)
        schema.add_field("total_chunks", DataType.INT64)
        schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=self._embedding.dim)

        index_params = self._client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector",
            index_type="HNSW",
            metric_type="COSINE",
            params={"M": 16, "efConstruction": 200},
        )
        self._client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
            num_partitions=16,
        )

    def _detect_hybrid_support(self) -> bool:
        assert self._client is not None
        try:
            desc = self._client.describe_collection(self.collection_name)
            fields = desc.get("fields", []) if isinstance(desc, dict) else []
            return any(f.get("name") == "sparse_vector" for f in fields if isinstance(f, dict))
        except Exception:
            return False

    def _safe_load_collection(self) -> None:
        assert self._client is not None
        try:
            self._client.load_collection(self.collection_name)
        except Exception as ex:
            logger.debug("load_collection 跳过或已加载: %s", ex)

    # ── 文档管理 ──────────────────────────────────────────────────────────────

    def add_documents(self, documents: List[Dict[str, Any]]) -> int:
        """
        批量导入文档到 Milvus 分层知识库。

        documents 格式:
          [{"title": "...", "content": "...", "layer": "textbook", "subject": "高等数学"}, ...]
        """
        prepared: List[Dict[str, Any]] = []
        texts_to_embed: List[str] = []

        for doc in documents:
            title = str(doc.get("title", "")).strip()[:250]
            content = str(doc.get("content", "")).strip()
            layer = self._normalize_layer(doc.get("layer"))
            subject = (str(doc.get("subject", "通用")).strip() or "通用")[:60]
            chunks = self._chunk_text(content, chunk_size=500)

            for i, chunk in enumerate(chunks):
                safe_chunk = chunk[:4000]
                doc_id = hashlib.md5(f"{layer}_{title}_{i}_{safe_chunk[:60]}".encode("utf-8")).hexdigest()
                prepared.append({
                    "id": doc_id,
                    "title": title,
                    "content": safe_chunk,
                    "layer": layer,
                    "subject": subject,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                })
                # 拼接标题与正文进行向量化，提升知识点标题语义命中率
                texts_to_embed.append(f"{title}\n{safe_chunk}" if title else safe_chunk)

        if not prepared:
            return 0

        vectors = self._embedding.embed_texts(texts_to_embed)
        rows: List[Dict[str, Any]] = []
        for item, vec in zip(prepared, vectors):
            row = dict(item)
            row["dense_vector"] = vec
            rows.append(row)

        if self._use_milvus and self._client is not None:
            # 注意：sparse_vector 由 Milvus BM25 Function 自动从 content 计算，无需传入；
            # 避免热路径频繁调用 flush() 引发 Milvus 段碎片与写入阻塞
            self._client.upsert(collection_name=self.collection_name, data=rows)
            logger.info("Milvus 知识库 [%s] 写入 %d 个文档片段", self.collection_name, len(rows))
        else:
            for row in rows:
                self._memory_docs[row["id"]] = row
            logger.info("内存降级知识库写入 %d 个文档片段", len(rows))

        return len(rows)

    async def add_documents_async(self, documents: List[Dict[str, Any]]) -> int:
        return await asyncio.to_thread(self.add_documents, documents)

    # ── 分层多路混合检索 ──────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int = 5,
        layer: Optional[str] = None,
        subject: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        多路混合召回：
          - Milvus 模式：Dense (HNSW + COSINE) + Sparse (BM25) + 原生 RRFRanker(k=60)
          - 离线降级模式：本地余弦向量召回 + 词法召回 + _rrf_fuse
        支持按 layer（Partition Key）与 subject 标量过滤；单层召回不足时自动跨层补充。
        """
        query = (query or "").strip()
        if not query:
            return []

        norm_layer = self._normalize_layer(layer) if layer and layer in VALID_LAYERS else None
        norm_subject = (subject or "").strip() or None

        if self._use_milvus and self._client is not None:
            return self._search_milvus(query, top_k=top_k, layer=norm_layer, subject=norm_subject)
        return self._search_memory(query, top_k=top_k, layer=norm_layer, subject=norm_subject)

    async def search_async(
        self,
        query: str,
        top_k: int = 5,
        layer: Optional[str] = None,
        subject: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        return await asyncio.to_thread(self.search, query, top_k, layer, subject)

    def _search_milvus(
        self,
        query: str,
        top_k: int,
        layer: Optional[str],
        subject: Optional[str],
    ) -> List[Dict[str, Any]]:
        query_vec = self._embedding.embed_text(query)
        primary_expr = self._build_filter_expr(layer=layer, subject=subject)

        hits = self._run_milvus_query(query, query_vec, top_k=top_k, filter_expr=primary_expr)

        # 若按 subject 过滤未命中，放宽 subject 约束重试本层
        if not hits and subject:
            relaxed_expr = self._build_filter_expr(layer=layer, subject=None)
            hits = self._run_milvus_query(query, query_vec, top_k=top_k, filter_expr=relaxed_expr)

        # 指定知识层召回不足时，跨层补充避免漏召
        if len(hits) < top_k and layer:
            cross_expr = f'layer != "{escape_milvus_str(layer)}"'
            extra = self._run_milvus_query(query, query_vec, top_k=top_k, filter_expr=cross_expr)
            seen_ids = {h.get("id") for h in hits if h.get("id")}
            for item in extra:
                if item.get("id") not in seen_ids:
                    hits.append(item)
                    seen_ids.add(item.get("id"))
                if len(hits) >= top_k:
                    break

        return hits[:top_k]

    def _run_milvus_query(
        self,
        query: str,
        query_vec: List[float],
        top_k: int,
        filter_expr: str,
    ) -> List[Dict[str, Any]]:
        assert self._client is not None
        recall_limit = max(top_k * 2, 8)

        if self._hybrid_enabled and AnnSearchRequest is not None and RRFRanker is not None:
            try:
                dense_req = AnnSearchRequest(
                    data=[query_vec],
                    anns_field="dense_vector",
                    param={"metric_type": "COSINE", "params": {"ef": 64}},
                    limit=recall_limit,
                    expr=filter_expr or None,
                )
                sparse_req = AnnSearchRequest(
                    data=[query],
                    anns_field="sparse_vector",
                    param={"metric_type": "BM25"},
                    limit=recall_limit,
                    expr=filter_expr or None,
                )
                raw = self._client.hybrid_search(
                    collection_name=self.collection_name,
                    reqs=[dense_req, sparse_req],
                    ranker=RRFRanker(k=60),
                    limit=top_k,
                    output_fields=self.OUTPUT_FIELDS,
                )
                return self._format_milvus_hits(
                    raw,
                    recall_paths=["milvus_dense", "milvus_bm25"],
                    is_rrf=True,
                    rrf_k=60,
                    num_legs=2,
                )
            except Exception as ex:
                logger.warning("Milvus hybrid_search 失败，回退至单路稠密向量检索: %s", ex)

        search_kwargs: Dict[str, Any] = {
            "collection_name": self.collection_name,
            "data": [query_vec],
            "anns_field": "dense_vector",
            "limit": top_k,
            "search_params": {"metric_type": "COSINE", "params": {"ef": 64}},
            "output_fields": self.OUTPUT_FIELDS,
        }
        if filter_expr:
            search_kwargs["filter"] = filter_expr

        raw = self._client.search(**search_kwargs)
        return self._format_milvus_hits(raw, recall_paths=["milvus_dense"], is_rrf=False)

    @staticmethod
    def _format_milvus_hits(
        raw_results: Any,
        recall_paths: List[str],
        *,
        is_rrf: bool = False,
        rrf_k: int = 60,
        num_legs: int = 2,
    ) -> List[Dict[str, Any]]:
        if not raw_results:
            return []
        first_batch = raw_results[0] if isinstance(raw_results, list) and raw_results else []
        max_rrf = (num_legs / float(rrf_k + 1)) if is_rrf and num_legs > 0 else 1.0
        formatted: List[Dict[str, Any]] = []
        for hit in first_batch:
            if not isinstance(hit, dict):
                continue
            entity = hit.get("entity") if isinstance(hit.get("entity"), dict) else hit
            score_raw = hit.get("distance", hit.get("score", 0.0))
            try:
                raw_val = float(score_raw)
            except (TypeError, ValueError):
                raw_val = 0.0

            if is_rrf:
                # 将 Milvus RRFRanker(k=60) 原始分数（两路理论上限 ~0.0328）归一化到 [0, 1]，
                # 同时保留 rrf_score 原值，防止下游 quality_gate(<0.45) 100% 误判 rag_miss
                score = round(min(1.0, max(0.0, raw_val / max_rrf)), 4) if raw_val > 0 else 0.0
                rrf_score: Optional[float] = round(raw_val, 6)
            else:
                score = round(min(1.0, max(0.0, raw_val)), 4)
                rrf_score = None

            item: Dict[str, Any] = {
                "id": entity.get("id", hit.get("id", "")),
                "title": entity.get("title", ""),
                "content": entity.get("content", ""),
                "layer": entity.get("layer", "textbook"),
                "subject": entity.get("subject", "通用"),
                "score": score,
                "score_type": "rrf_normalized" if is_rrf else "cosine",
                "chunk": entity.get("chunk_index", 0),
                "recall_paths": list(recall_paths),
            }
            if rrf_score is not None:
                item["rrf_score"] = rrf_score
            formatted.append(item)
        return formatted

    @staticmethod
    def _build_filter_expr(layer: Optional[str] = None, subject: Optional[str] = None) -> str:
        clauses: List[str] = []
        if layer and layer in VALID_LAYERS:
            clauses.append(f'layer == "{escape_milvus_str(layer)}"')
        if subject:
            clauses.append(f'subject == "{escape_milvus_str(subject)}"')
        return " and ".join(clauses)

    # ── 离线内存降级混合检索 ──────────────────────────────────────────────────

    def _search_memory(
        self,
        query: str,
        top_k: int,
        layer: Optional[str],
        subject: Optional[str],
    ) -> List[Dict[str, Any]]:
        target_layers = [layer] if layer in VALID_LAYERS else list(VALID_LAYERS)
        query_vec = self._embedding.embed_text(query)

        vector_hits = self._memory_vector_recall(query_vec, target_layers, subject=subject, limit=max(top_k * 2, 8))
        if not vector_hits and subject:
            vector_hits = self._memory_vector_recall(query_vec, target_layers, subject=None, limit=max(top_k * 2, 8))
        if len(vector_hits) < top_k and layer in VALID_LAYERS:
            other_layers = [l for l in VALID_LAYERS if l not in target_layers]
            vector_hits.extend(self._memory_vector_recall(query_vec, other_layers, subject=None, limit=top_k))

        lexical_hits = self._memory_lexical_recall(
            query,
            target_layers=target_layers if layer in VALID_LAYERS else None,
            subject=subject,
            limit=max(top_k * 2, 8),
        )
        return self._rrf_fuse(vector_hits, lexical_hits, top_k=top_k)

    def _memory_vector_recall(
        self,
        query_vec: List[float],
        layers: List[str],
        subject: Optional[str],
        limit: int,
    ) -> List[Dict[str, Any]]:
        candidates: List[Dict[str, Any]] = []
        for row in self._memory_docs.values():
            if row["layer"] not in layers:
                continue
            if subject and row["subject"] != subject:
                continue
            sim = cosine_similarity(query_vec, row["dense_vector"])
            candidates.append({
                "id": row["id"],
                "title": row["title"],
                "content": row["content"],
                "layer": row["layer"],
                "subject": row["subject"],
                "score": round(max(0.0, sim), 4),
                "chunk": row["chunk_index"],
                "recall_path": "vector",
            })
        candidates.sort(key=lambda x: x["score"], reverse=True)
        return candidates[:limit]

    def _memory_lexical_recall(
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
        for item in self._memory_docs.values():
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
                        "id": item["id"],
                        "title": item["title"],
                        "content": item["content"],
                        "layer": item["layer"],
                        "subject": item["subject"],
                        "score": norm_score,
                        "chunk": item["chunk_index"],
                        "recall_path": "lexical",
                    },
                ))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [entry for _, entry in scored[:limit]]

    # ── 统计与运维元信息 ──────────────────────────────────────────────────────

    @property
    def doc_count(self) -> int:
        if self._use_milvus and self._client is not None:
            try:
                res = self._client.query(
                    collection_name=self.collection_name,
                    filter="",
                    output_fields=["count(*)"],
                )
                if res and isinstance(res, list) and isinstance(res[0], dict):
                    return int(res[0].get("count(*)", 0))
            except Exception:
                try:
                    stats = self._client.get_collection_stats(self.collection_name)
                    return int(stats.get("row_count", 0))
                except Exception:
                    return 0
        return len(self._memory_docs)

    async def doc_count_async(self) -> int:
        return await asyncio.to_thread(lambda: self.doc_count)

    def layer_stats(self) -> Dict[str, int]:
        counts = {layer: 0 for layer in VALID_LAYERS}
        if self._use_milvus and self._client is not None:
            for layer in VALID_LAYERS:
                try:
                    res = self._client.query(
                        collection_name=self.collection_name,
                        filter=f'layer == "{escape_milvus_str(layer)}"',
                        output_fields=["count(*)"],
                    )
                    if res and isinstance(res, list) and isinstance(res[0], dict):
                        counts[layer] = int(res[0].get("count(*)", 0))
                except Exception as ex:
                    logger.warning("查询 Milvus 分层统计失败 [%s]: %s", layer, ex)
            return counts

        for row in self._memory_docs.values():
            layer = row.get("layer", self.DEFAULT_LAYER)
            if layer in counts:
                counts[layer] += 1
        return counts

    async def layer_stats_async(self) -> Dict[str, int]:
        return await asyncio.to_thread(self.layer_stats)

    def backend_info(self) -> Dict[str, Any]:
        return {
            "backend": "milvus" if self._use_milvus else "memory_fallback",
            "milvus_uri": self.milvus_uri if self._use_milvus else None,
            "collection": self.collection_name,
            "hybrid_search": self._hybrid_enabled if self._use_milvus else True,
            "partition_key": "layer",
            "dense_index": "HNSW (COSINE)",
            "sparse_index": "SPARSE_INVERTED_INDEX (BM25)" if self._hybrid_enabled else "none",
            "embedding": self._embedding.info(),
        }

    # ── MCP 工具 handler ─────────────────────────────────────────────────────

    async def search_handler(self, params: Dict[str, Any], context: Any) -> List[Dict[str, Any]]:
        query = str(params.get("query", "")).strip()
        top_k = int(params.get("top_k", 5) or 5)
        layer = params.get("layer")
        subject = params.get("subject")
        return await self.search_async(query, top_k=top_k, layer=layer, subject=subject)

    # ── RRF 融合与切分辅助 ────────────────────────────────────────────────────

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
            return hashlib.md5(
                f"{item.get('layer')}|{item.get('title')}|{item.get('content', '')[:80]}".encode("utf-8")
            ).hexdigest()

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
                bigrams.append(chunk[i : i + 2])
        return list(dict.fromkeys(words + bigrams))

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
        logger.info("已导入默认教育分层知识库: %d 篇文档", len(default_docs))
