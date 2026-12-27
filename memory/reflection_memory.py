"""
知路教育辅导平台 —— Reflexion 跨会话反思经验库（Milvus）与 Bad Case 持久化采集库

核心设计：
  1. ReflectionMemory（Milvus Collection: zhilu_reflection_memory）：
     - 存储经过验证（重试通过或人工审核确认）的可复用教学避坑教训（Lesson Learned）
     - 以 `agent_type` 作为 Partition Key，配合 `subject` 倒排索引与 HNSW/COSINE 向量召回
     - 防毒护栏：仅召回 `verified=True` 且高相似度（默认 >= 0.78）的 Top-2 教训；写入前做 PII 脱敏与高相似度去重
     - 离线/单测弹性兜底：Milvus 不可达时自动降级为内存向量检索模式

  2. BadCaseStore（JSONL 异步草稿池 + 内存统计视图）：
     - 捕获 P0（用户纠偏/点踩/重试仍失败）、P1（在线自检拦截并重试成功的暗病）、P2（降级观察）
     - 自动脱敏手机号、邮箱、身份证号等敏感信息，并按 (primary_agent, failure_reason, normalized_query) 聚合频次
     - 支持人工审核确认（verify），审核后可将教训晋升入 ReflectionMemory
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import pathlib
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from core.embedding import EmbeddingService, cosine_similarity
from mcp.knowledge_base import escape_milvus_str

try:
    from pymilvus import DataType, MilvusClient
    _PYMILVUS_AVAILABLE = True
except Exception:  # pragma: no cover
    DataType = None  # type: ignore
    MilvusClient = None  # type: ignore
    _PYMILVUS_AVAILABLE = False

logger = logging.getLogger(__name__)


# ── PII 脱敏工具 ──────────────────────────────────────────────────────────────

_PII_PATTERNS = [
    (re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "[PHONE]"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[EMAIL]"),
    (re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"), "[ID_CARD]"),
]


def redact_pii(text: str) -> str:
    """对落盘的反思教训与 Bad Case 文本执行基础 PII 脱敏。"""
    cleaned = (text or "").encode("utf-8", errors="ignore").decode("utf-8")
    for pattern, token in _PII_PATTERNS:
        cleaned = pattern.sub(token, cleaned)
    return cleaned


# ── 数据结构 ──────────────────────────────────────────────────────────────────

@dataclass
class ReflectionLesson:
    lesson_id:      str
    agent_type:     str
    subject:        str
    query_pattern:  str
    failure_reason: str
    lesson:         str
    verified:       bool = True
    hit_count:      int = 1
    score:          float = 1.0
    created_at:     str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class BadCaseRecord:
    case_id:              str
    timestamp:            str
    priority:             str  # P0 | P1 | P2
    trigger_source:       str  # hard_rule | llm_checklist | user_correction | user_feedback
    failure_reason:       str
    user_id_hash:         str
    conv_id:              str
    request_id:           str
    message:              str
    intent:               Optional[str]
    primary_agent:        Optional[str]
    supporting_agents:    List[str] = field(default_factory=list)
    first_draft_response: str = ""
    final_response:       str = ""
    fix_instruction:      str = ""
    lesson:               str = ""
    graph_trace:          List[str] = field(default_factory=list)
    tools_used:           List[str] = field(default_factory=list)
    status:               str = "pending"  # pending | verified | fixed | dismissed
    frequency:            int = 1
    expected_intent:      Optional[str] = None
    reviewer_note:        str = ""


# ── Reflexion 跨会话反思经验库（Milvus + 离线内存降级）────────────────────────

class ReflectionMemory:
    """基于 Milvus 的跨会话教学反思经验库（支持高阈值召回、去重与离线内存降级）。"""

    DEFAULT_COLLECTION = "zhilu_reflection_memory"
    OUTPUT_FIELDS = [
        "id",
        "agent_type",
        "subject",
        "query_pattern",
        "failure_reason",
        "lesson",
        "verified",
        "hit_count",
        "created_at",
    ]

    def __init__(
        self,
        milvus_uri: Optional[str] = None,
        milvus_token: Optional[str] = None,
        milvus_db: Optional[str] = None,
        collection_name: Optional[str] = None,
        embedding_service: Optional[EmbeddingService] = None,
        milvus_client: Optional[Any] = None,
        dedup_threshold: float = 0.92,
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
            os.getenv("MILVUS_REFLECTION_COLLECTION", self.DEFAULT_COLLECTION).strip()
            if collection_name is None
            else str(collection_name).strip()
        )
        self._embedding = embedding_service or EmbeddingService()
        self._dedup_threshold = float(dedup_threshold)
        self._client: Optional[Any] = None
        self._use_milvus = False

        # 离线/测试降级内存库
        self._memory_lessons: Dict[str, Dict[str, Any]] = {}

        if milvus_client is not None:
            self._client = milvus_client
            self._use_milvus = True
            self._ensure_collection()
        else:
            self._connect_milvus()

    def _connect_milvus(self) -> None:
        if not _PYMILVUS_AVAILABLE or not self.milvus_uri:
            return
        try:
            timeout = float(os.getenv("MILVUS_CONNECT_TIMEOUT_S", "3"))
            kwargs: Dict[str, Any] = {"uri": self.milvus_uri, "timeout": timeout}
            if self.milvus_token:
                kwargs["token"] = self.milvus_token
            if self.milvus_db and self.milvus_db != "default":
                kwargs["db_name"] = self.milvus_db

            client = MilvusClient(**kwargs)
            client.list_collections()
            self._client = client
            self._use_milvus = True
            self._ensure_collection()
            logger.info("Reflexion 经验库已连接 Milvus: collection=%s", self.collection_name)
        except Exception as ex:
            logger.warning("Reflexion 经验库 Milvus 不可用 (%s)，降级为内存模式", ex)
            self._client = None
            self._use_milvus = False

    def _ensure_collection(self) -> None:
        assert self._client is not None
        if self._client.has_collection(self.collection_name):
            try:
                self._client.load_collection(self.collection_name)
            except Exception:
                pass
            return

        schema = self._client.create_schema(auto_id=False, enable_dynamic_field=True)
        schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=64)
        schema.add_field("agent_type", DataType.VARCHAR, max_length=32, is_partition_key=True)
        schema.add_field("subject", DataType.VARCHAR, max_length=64)
        schema.add_field("query_pattern", DataType.VARCHAR, max_length=512)
        schema.add_field("failure_reason", DataType.VARCHAR, max_length=64)
        schema.add_field("lesson", DataType.VARCHAR, max_length=1024)
        schema.add_field("verified", DataType.BOOL)
        schema.add_field("hit_count", DataType.INT64)
        schema.add_field("created_at", DataType.VARCHAR, max_length=64)
        schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=self._embedding.dim)

        index_params = self._client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector",
            index_type="HNSW",
            metric_type="COSINE",
            params={"M": 16, "efConstruction": 128},
        )
        index_params.add_index(field_name="subject", index_type="INVERTED")

        self._client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
            num_partitions=8,
        )
        try:
            self._client.load_collection(self.collection_name)
        except Exception:
            pass

    def backend_info(self) -> Dict[str, Any]:
        return {
            "backend": "milvus" if self._use_milvus else "memory_fallback",
            "collection": self.collection_name,
            "count": self.count(),
        }

    def count(self) -> int:
        if self._use_milvus and self._client is not None:
            try:
                rows = self._client.query(
                    collection_name=self.collection_name,
                    filter='id != ""',
                    output_fields=["count(*)"],
                )
                if rows and isinstance(rows[0], dict) and "count(*)" in rows[0]:
                    return int(rows[0]["count(*)"])
            except Exception:
                pass
        return len(self._memory_lessons)

    def save_lesson(
        self,
        *,
        agent_type: str,
        query_pattern: str,
        failure_reason: str,
        lesson: str,
        subject: str = "通用",
        verified: bool = True,
    ) -> Optional[ReflectionLesson]:
        """
        保存经过验证的反思教训（默认拒绝未验证教训以防止自我污染）。
        若同 Agent 下已存在极高相似度教训（>= dedup_threshold），则合并计频而不重复插入。
        """
        if not verified:
            logger.debug("跳过未验证的反思教训入库: agent=%s reason=%s", agent_type, failure_reason)
            return None

        clean_lesson = redact_pii(lesson).strip()[:900]
        clean_pattern = redact_pii(query_pattern).strip()[:480]
        clean_subject = redact_pii(subject or "通用").strip()[:60] or "通用"
        clean_agent = (agent_type or "general").strip().lower()[:30]
        clean_reason = (failure_reason or "unknown").strip()[:60]

        if not clean_lesson:
            return None

        # 检索向量严格对齐「学科 + 触发问题模式」，确保答前按学生新提问召回时不因教训正文过长而稀释相似度
        embed_text = f"{clean_subject} {clean_pattern}".strip() or clean_lesson
        vec = self._embedding.embed_text(embed_text)
        lesson_id = hashlib.md5(f"{clean_agent}|{clean_pattern}|{clean_lesson}".encode("utf-8")).hexdigest()[:24]

        # 精确 ID 去重或极高相似度语义去重：命中时仅累加 hit_count 而不重复插入
        existing = self.recall_lessons(
            query=clean_pattern or clean_lesson,
            agent_type=clean_agent,
            subject=clean_subject,
            top_k=1,
            min_score=self._dedup_threshold,
        )
        if existing and (existing[0].lesson_id == lesson_id or existing[0].lesson == clean_lesson):
            hit = existing[0]
            new_hits = hit.hit_count + 1
            self._update_hit_count(hit.lesson_id, new_hits, vec, hit)
            return ReflectionLesson(
                lesson_id=hit.lesson_id,
                agent_type=hit.agent_type,
                subject=hit.subject,
                query_pattern=hit.query_pattern,
                failure_reason=hit.failure_reason,
                lesson=hit.lesson,
                verified=True,
                hit_count=new_hits,
                score=hit.score,
                created_at=hit.created_at,
            )

        created_at = datetime.now().isoformat()
        row = {
            "id": lesson_id,
            "agent_type": clean_agent,
            "subject": clean_subject,
            "query_pattern": clean_pattern,
            "failure_reason": clean_reason,
            "lesson": clean_lesson,
            "verified": True,
            "hit_count": 1,
            "created_at": created_at,
            "dense_vector": vec,
        }

        if self._use_milvus and self._client is not None:
            try:
                self._client.upsert(collection_name=self.collection_name, data=[row])
            except Exception as ex:
                logger.warning("Milvus 写入反思教训失败，回退内存保存: %s", ex)
                self._memory_lessons[lesson_id] = row
        else:
            self._memory_lessons[lesson_id] = row

        return ReflectionLesson(
            lesson_id=lesson_id,
            agent_type=clean_agent,
            subject=clean_subject,
            query_pattern=clean_pattern,
            failure_reason=clean_reason,
            lesson=clean_lesson,
            verified=True,
            hit_count=1,
            score=1.0,
            created_at=created_at,
        )

    async def save_lesson_async(self, **kwargs: Any) -> Optional[ReflectionLesson]:
        return await asyncio.to_thread(self.save_lesson, **kwargs)

    def _update_hit_count(
        self,
        lesson_id: str,
        hit_count: int,
        vec: List[float],
        lesson: ReflectionLesson,
    ) -> None:
        row = {
            "id": lesson_id,
            "agent_type": lesson.agent_type,
            "subject": lesson.subject,
            "query_pattern": lesson.query_pattern,
            "failure_reason": lesson.failure_reason,
            "lesson": lesson.lesson,
            "verified": True,
            "hit_count": hit_count,
            "created_at": lesson.created_at,
            "dense_vector": vec,
        }
        if self._use_milvus and self._client is not None:
            try:
                self._client.upsert(collection_name=self.collection_name, data=[row])
                return
            except Exception:
                pass
        if lesson_id in self._memory_lessons:
            self._memory_lessons[lesson_id]["hit_count"] = hit_count

    def recall_lessons(
        self,
        *,
        query: str,
        agent_type: str,
        subject: Optional[str] = None,
        top_k: int = 2,
        min_score: float = 0.78,
    ) -> List[ReflectionLesson]:
        """按 Agent 分区召回高相似度（>= min_score）的已验证历史避坑教训。"""
        clean_query = (query or "").strip()
        if not clean_query or top_k <= 0:
            return []

        clean_agent = (agent_type or "general").strip().lower()
        q_vec = self._embedding.embed_text(f"{subject or ''} {clean_query}".strip())

        if self._use_milvus and self._client is not None:
            try:
                expr = f'agent_type == "{escape_milvus_str(clean_agent)}"'
                raw = self._client.search(
                    collection_name=self.collection_name,
                    data=[q_vec],
                    anns_field="dense_vector",
                    filter=expr,
                    limit=max(top_k * 2, 4),
                    search_params={"metric_type": "COSINE", "params": {"ef": 64}},
                    output_fields=self.OUTPUT_FIELDS,
                )
                return self._filter_and_rank_milvus_hits(raw, subject=subject, top_k=top_k, min_score=min_score)
            except Exception as ex:
                logger.warning("Milvus 召回反思教训失败，回退内存检索: %s", ex)

        scored: List[tuple[float, Dict[str, Any]]] = []
        for row in self._memory_lessons.values():
            if row.get("agent_type") != clean_agent or not row.get("verified"):
                continue
            sim = cosine_similarity(q_vec, row["dense_vector"])
            # 学科一致时给微小加权（不超过 1.0），但不强行跨过低相似度门槛
            eff_score = min(1.0, sim + 0.03) if (subject and row.get("subject") == subject and sim >= min_score * 0.95) else sim
            if eff_score >= min_score:
                scored.append((eff_score, row))

        scored.sort(key=lambda pair: (pair[0], pair[1].get("hit_count", 1)), reverse=True)
        return [
            ReflectionLesson(
                lesson_id=row["id"],
                agent_type=row["agent_type"],
                subject=row.get("subject", "通用"),
                query_pattern=row.get("query_pattern", ""),
                failure_reason=row.get("failure_reason", ""),
                lesson=row.get("lesson", ""),
                verified=bool(row.get("verified", True)),
                hit_count=int(row.get("hit_count", 1)),
                score=round(score, 4),
                created_at=row.get("created_at", ""),
            )
            for score, row in scored[:top_k]
        ]

    async def recall_lessons_async(self, **kwargs: Any) -> List[ReflectionLesson]:
        return await asyncio.to_thread(self.recall_lessons, **kwargs)

    @staticmethod
    def _filter_and_rank_milvus_hits(
        raw: Any,
        *,
        subject: Optional[str],
        top_k: int,
        min_score: float,
    ) -> List[ReflectionLesson]:
        batch = raw[0] if isinstance(raw, list) and raw else []
        results: List[ReflectionLesson] = []
        for hit in batch:
            if not isinstance(hit, dict):
                continue
            entity = hit.get("entity") if isinstance(hit.get("entity"), dict) else hit
            if not entity.get("verified", True):
                continue
            score = float(hit.get("distance", hit.get("score", 0.0)) or 0.0)
            if subject and entity.get("subject") == subject and score >= min_score * 0.95:
                score = min(1.0, score + 0.03)
            if score < min_score:
                continue
            results.append(
                ReflectionLesson(
                    lesson_id=str(entity.get("id", hit.get("id", ""))),
                    agent_type=str(entity.get("agent_type", "general")),
                    subject=str(entity.get("subject", "通用")),
                    query_pattern=str(entity.get("query_pattern", "")),
                    failure_reason=str(entity.get("failure_reason", "")),
                    lesson=str(entity.get("lesson", "")),
                    verified=bool(entity.get("verified", True)),
                    hit_count=int(entity.get("hit_count", 1)),
                    score=round(score, 4),
                    created_at=str(entity.get("created_at", "")),
                )
            )
        results.sort(key=lambda r: (r.score, r.hit_count), reverse=True)
        return results[:top_k]

    def list_lessons(self, agent_type: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        safe_limit = max(1, min(200, int(limit or 50)))
        if self._use_milvus and self._client is not None:
            try:
                expr = (
                    f'agent_type == "{escape_milvus_str(agent_type)}"'
                    if agent_type
                    else 'id != ""'
                )
                try:
                    rows = self._client.query(
                        collection_name=self.collection_name,
                        filter=expr,
                        output_fields=self.OUTPUT_FIELDS,
                        limit=safe_limit,
                    )
                except TypeError:
                    rows = self._client.query(
                        collection_name=self.collection_name,
                        filter=expr,
                        output_fields=self.OUTPUT_FIELDS,
                    )
                items = []
                for row in list(rows or []):
                    item = dict(row)
                    if "id" in item and "lesson_id" not in item:
                        item["lesson_id"] = item["id"]
                    items.append(item)
                items.sort(key=lambda r: int(r.get("hit_count", 1)), reverse=True)
                return items[:safe_limit]
            except Exception:
                pass

        items = []
        for row in self._memory_lessons.values():
            if not agent_type or row.get("agent_type") == agent_type:
                item = {k: v for k, v in row.items() if k != "dense_vector"}
                if "id" in item and "lesson_id" not in item:
                    item["lesson_id"] = item["id"]
                items.append(item)
        items.sort(key=lambda r: int(r.get("hit_count", 1)), reverse=True)
        return items[:safe_limit]

    async def list_lessons_async(self, agent_type: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        return await asyncio.to_thread(self.list_lessons, agent_type, limit)

    async def backend_info_async(self) -> Dict[str, Any]:
        return await asyncio.to_thread(self.backend_info)


# ── Bad Case 采集与审核池（JSONL 持久化 + 聚类计频）───────────────────────────

class BadCaseStore:
    """Bad Case 轻量持久化存储（JSONL），支持脱敏、去重计频、线程锁原子落盘、状态审核与统计分析。"""

    def __init__(self, store_path: Optional[str] = None):
        import threading
        raw_path = (
            os.getenv("BAD_CASE_STORE_PATH", "./data/eval/bad_cases.jsonl").strip()
            if store_path is None
            else str(store_path).strip()
        )
        self._path = pathlib.Path(raw_path) if raw_path else None
        self._lock = threading.Lock()
        self._records: Dict[str, BadCaseRecord] = {}
        self._dedup_index: Dict[str, str] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        if self._path is None or not self._path.exists():
            return
        try:
            for line in self._path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                rec = BadCaseRecord(**data)
                self._records[rec.case_id] = rec
                self._dedup_index[self._dedup_key(rec.primary_agent, rec.failure_reason, rec.message)] = rec.case_id
        except Exception as ex:
            logger.warning("加载已有 Bad Case 文件失败: %s", ex)

    @staticmethod
    def _hash_user_id(user_id: str) -> str:
        return hashlib.sha256((user_id or "anonymous").encode("utf-8")).hexdigest()[:12]

    @staticmethod
    def _dedup_key(primary_agent: Optional[str], failure_reason: str, message: str) -> str:
        norm_msg = re.sub(r"\s+", "", (message or "").lower())[:80]
        raw = f"{primary_agent or 'unknown'}|{failure_reason or 'unknown'}|{norm_msg}"
        return hashlib.md5(raw.encode("utf-8")).hexdigest()

    def _persist_all_locked(self) -> None:
        """在持有 self._lock 时通过临时文件 + os.replace() 原子落盘，防并发损坏与半写截断。"""
        if self._path is None:
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            lines = [
                json.dumps(asdict(rec), ensure_ascii=False)
                for rec in list(self._records.values())
            ]
            payload = "\n".join(lines) + ("\n" if lines else "")
            tmp_path = self._path.with_name(f".{self._path.name}.{uuid.uuid4().hex[:8]}.tmp")
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(tmp_path, self._path)
        except Exception as ex:
            logger.warning("持久化 Bad Case 失败: %s", ex)

    def _persist_all(self) -> None:
        with self._lock:
            self._persist_all_locked()

    def record_case(
        self,
        *,
        priority: str,
        trigger_source: str,
        failure_reason: str,
        user_id: str,
        conv_id: str,
        request_id: str,
        message: str,
        intent: Optional[str] = None,
        primary_agent: Optional[str] = None,
        supporting_agents: Optional[List[str]] = None,
        first_draft_response: str = "",
        final_response: str = "",
        fix_instruction: str = "",
        lesson: str = "",
        graph_trace: Optional[List[str]] = None,
        tools_used: Optional[List[str]] = None,
        expected_intent: Optional[str] = None,
    ) -> BadCaseRecord:
        clean_msg = redact_pii(message)[:500]
        clean_draft = redact_pii(first_draft_response)[:1200]
        clean_final = redact_pii(final_response)[:1200]
        clean_fix = redact_pii(fix_instruction)[:400]
        clean_lesson = redact_pii(lesson)[:600]
        dedup_k = self._dedup_key(primary_agent, failure_reason, clean_msg)

        with self._lock:
            existing_id = self._dedup_index.get(dedup_k)
            if existing_id and existing_id in self._records:
                existing = self._records[existing_id]
                existing.frequency += 1
                existing.timestamp = datetime.now().isoformat()
                if priority == "P0":
                    existing.priority = "P0"
                if clean_final:
                    existing.final_response = clean_final
                if clean_lesson and not existing.lesson:
                    existing.lesson = clean_lesson
                self._persist_all_locked()
                return existing

            case_id = f"bc_{uuid.uuid4().hex[:10]}"
            rec = BadCaseRecord(
                case_id=case_id,
                timestamp=datetime.now().isoformat(),
                priority=priority if priority in ("P0", "P1", "P2") else "P1",
                trigger_source=trigger_source,
                failure_reason=failure_reason or "unknown",
                user_id_hash=self._hash_user_id(user_id),
                conv_id=conv_id,
                request_id=request_id,
                message=clean_msg,
                intent=intent,
                primary_agent=primary_agent,
                supporting_agents=list(supporting_agents or []),
                first_draft_response=clean_draft,
                final_response=clean_final,
                fix_instruction=clean_fix,
                lesson=clean_lesson,
                graph_trace=list(graph_trace or []),
                tools_used=list(tools_used or []),
                expected_intent=expected_intent,
            )
            self._records[case_id] = rec
            self._dedup_index[dedup_k] = case_id
            self._persist_all_locked()
            return rec

    async def record_case_async(self, **kwargs: Any) -> BadCaseRecord:
        return await asyncio.to_thread(self.record_case, **kwargs)

    def get_case(self, case_id: str) -> Optional[BadCaseRecord]:
        with self._lock:
            return self._records.get(case_id)

    def verify_case(
        self,
        case_id: str,
        *,
        status: str = "verified",
        expected_intent: Optional[str] = None,
        lesson: Optional[str] = None,
        reviewer_note: str = "",
    ) -> Optional[BadCaseRecord]:
        with self._lock:
            rec = self._records.get(case_id)
            if rec is None:
                return None
            if status in ("pending", "verified", "fixed", "dismissed"):
                rec.status = status
            if expected_intent:
                rec.expected_intent = expected_intent
            if lesson is not None and lesson.strip():
                rec.lesson = redact_pii(lesson).strip()[:600]
            if reviewer_note:
                rec.reviewer_note = redact_pii(reviewer_note).strip()[:300]
            self._persist_all_locked()
            return rec

    async def verify_case_async(self, case_id: str, **kwargs: Any) -> Optional[BadCaseRecord]:
        return await asyncio.to_thread(self.verify_case, case_id, **kwargs)

    def list_cases(
        self,
        *,
        priority: Optional[str] = None,
        status: Optional[str] = None,
        failure_reason: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._records.values())
        if priority:
            items = [r for r in items if r.priority == priority]
        if status:
            items = [r for r in items if r.status == status]
        if failure_reason:
            items = [r for r in items if r.failure_reason == failure_reason]
        items.sort(key=lambda r: (r.priority, -r.frequency, r.timestamp))
        return [asdict(r) for r in items[: max(1, min(200, int(limit or 50)))]]

    def stats(self) -> Dict[str, Any]:
        by_priority: Dict[str, int] = {"P0": 0, "P1": 0, "P2": 0}
        by_reason: Dict[str, int] = {}
        by_status: Dict[str, int] = {}
        total_occurrences = 0
        with self._lock:
            records = list(self._records.values())
        for r in records:
            by_priority[r.priority] = by_priority.get(r.priority, 0) + 1
            by_reason[r.failure_reason] = by_reason.get(r.failure_reason, 0) + r.frequency
            by_status[r.status] = by_status.get(r.status, 0) + 1
            total_occurrences += r.frequency
        return {
            "total": len(records),
            "unique_cases": len(records),
            "total_occurrences": total_occurrences,
            "by_priority": by_priority,
            "by_reason": by_reason,
            "by_status": by_status,
            "store_path": str(self._path) if self._path else "memory_only",
        }
