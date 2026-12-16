"""
知路教育辅导平台 —— 分层记忆与多轮连续性管理（Redis + Milvus）

三级记忆架构：
  1. 工作记忆（Redis）—— 当前辅导会话的最近 N 条消息与会话摘要，毫秒级读写
  2. 情景记忆（Milvus Collection: zhilu_episodic_memory）—— 超阈值自动压缩摘要并向量化沉淀，
     以 `user_id` 作为 Partition Key，支持 HNSW + COSINE 跨会话语义检索
  3. 学生学情画像（Redis 持久化 KV + 用户级并发锁）—— 提炼并增量更新年级、目标考试、
     薄弱知识点、已掌握主题与学习偏好，避免并发请求互相覆盖画像
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

import redis.asyncio as redis
from anthropic import AsyncAnthropic

from core.embedding import EmbeddingService, cosine_similarity
from core.llm_utils import extract_text_content
from mcp.knowledge_base import escape_milvus_str

try:
    from pymilvus import DataType, MilvusClient
    _PYMILVUS_AVAILABLE = True
except Exception:  # pragma: no cover
    DataType = None  # type: ignore
    MilvusClient = None  # type: ignore
    _PYMILVUS_AVAILABLE = False

logger = logging.getLogger(__name__)


class MsgRole(Enum):
    USER      = "user"
    ASSISTANT = "assistant"
    SYSTEM    = "system"


@dataclass
class Message:
    role:       MsgRole
    content:    str
    timestamp:  datetime = field(default_factory=datetime.now)
    metadata:   Dict[str, Any] = field(default_factory=dict)


@dataclass
class MemoryContext:
    """传给 Agent 的完整上下文。"""
    recent_messages:  List[Message]   # 工作记忆：最近对话
    relevant_history: List[str]       # 情景记忆：语义相关的历史片段
    user_profile:     Dict[str, Any]  # 用户画像：偏好、薄弱点、目标考试
    summary:          str             # 当前会话摘要（压缩后）

    @staticmethod
    def _clean(text: str) -> str:
        """移除 Unicode 代理字符，防止编码错误。"""
        return text.encode("utf-8", errors="ignore").decode("utf-8")

    def to_prompt_text(self) -> str:
        """将记忆上下文格式化为 LLM 可用的文本。"""
        parts = []
        if self.summary:
            parts.append(f"[会话摘要]\n{self._clean(self.summary)}")
        if self.relevant_history:
            parts.append("[相关历史]\n" + "\n".join(f"- {self._clean(h)}" for h in self.relevant_history[:3]))
        if self.user_profile:
            parts.append(f"[学生学情画像]\n{json.dumps(self.user_profile, ensure_ascii=False)}")
        if self.recent_messages:
            parts.append("[最近对话]")
            for m in self.recent_messages[-8:]:
                parts.append(f"{m.role.value}: {self._clean(m.content)}")
        return "\n\n".join(parts)


class MemoryManager:
    """
    三级记忆管理器（Redis + Milvus）。

    - 工作记忆与会话摘要存 Redis（TTL 24h）
    - 学生学情画像以结构化 JSON 持久化存 Redis（无短 TTL，且带用户级 asyncio.Lock 防并发覆盖）
    - 情景记忆存 Milvus（强 Schema + user_id Partition Key + HNSW/COSINE），支持跨会话语义召回
    """

    WORKING_MAX   = 20    # 工作记忆最大条数，超过则触发压缩
    COMPRESS_AT   = 15    # 达到此条数时压缩，保留摘要 + 最近 5 条
    HISTORY_TOP_K = 5     # 情景记忆检索返回条数
    SUMMARY_MAX_CHARS = 800
    DEFAULT_EPISODIC_COLLECTION = "zhilu_episodic_memory"

    def __init__(
        self,
        redis_url:    str = "redis://localhost:6379/0",
        milvus_uri:   Optional[str] = None,
        milvus_token: Optional[str] = None,
        milvus_db:    Optional[str] = None,
        episodic_collection: Optional[str] = None,
        embedding_service: Optional[EmbeddingService] = None,
        milvus_client: Optional[Any] = None,
        redis_client: Optional[Any] = None,
        api_key:      str = "",
        base_url:     Optional[str] = None,
        model:        str = "claude-3-5-sonnet-20241022",
    ):
        kwargs: Dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = AsyncAnthropic(**kwargs)
        self._model  = model

        self._redis = redis_client or redis.from_url(redis_url, decode_responses=True)
        self._embedding = embedding_service or EmbeddingService()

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
        self.episodic_collection = (
            os.getenv("MILVUS_EPISODIC_COLLECTION", self.DEFAULT_EPISODIC_COLLECTION).strip()
            if episodic_collection is None
            else str(episodic_collection).strip()
        )

        self._milvus: Optional[Any] = None
        self._use_milvus = False
        self._memory_episodic: List[Dict[str, Any]] = []
        self._memory_profiles: Dict[str, Dict[str, Any]] = {}
        self._profile_locks: Dict[str, asyncio.Lock] = {}

        if milvus_client is not None:
            self._milvus = milvus_client
            self._use_milvus = True
            self._ensure_episodic_collection()
        else:
            self._connect_milvus()

    # ── Milvus 情景记忆 Collection 初始化 ─────────────────────────────────────

    def _connect_milvus(self) -> None:
        if not _PYMILVUS_AVAILABLE:
            logger.warning("pymilvus 未安装，情景记忆降级为内存模式")
            return
        try:
            connect_timeout = float(os.getenv("MILVUS_CONNECT_TIMEOUT_S", "3"))
            kwargs: Dict[str, Any] = {"uri": self.milvus_uri, "timeout": connect_timeout}
            if self.milvus_token:
                kwargs["token"] = self.milvus_token
            if self.milvus_db and self.milvus_db != "default":
                kwargs["db_name"] = self.milvus_db

            client = MilvusClient(**kwargs)
            client.list_collections()
            self._milvus = client
            self._use_milvus = True
            self._ensure_episodic_collection()
            logger.info(
                "情景记忆已连接 Milvus: uri=%s, collection=%s, dim=%d",
                self.milvus_uri,
                self.episodic_collection,
                self._embedding.dim,
            )
        except Exception as ex:
            logger.warning("情景记忆 Milvus 不可用 (%s: %s)，降级为内存模式", self.milvus_uri, ex)
            self._milvus = None
            self._use_milvus = False

    def _ensure_episodic_collection(self) -> None:
        assert self._milvus is not None
        if self._milvus.has_collection(self.episodic_collection):
            try:
                self._milvus.load_collection(self.episodic_collection)
            except Exception:
                pass
            return

        schema = self._milvus.create_schema(auto_id=False, enable_dynamic_field=True)
        schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=64)
        schema.add_field("user_id", DataType.VARCHAR, max_length=64, is_partition_key=True)
        schema.add_field("conv_id", DataType.VARCHAR, max_length=64)
        schema.add_field("summary", DataType.VARCHAR, max_length=2048)
        schema.add_field("full_text", DataType.VARCHAR, max_length=2048)
        schema.add_field("ts", DataType.VARCHAR, max_length=64)
        schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=self._embedding.dim)

        index_params = self._milvus.prepare_index_params()
        index_params.add_index(
            field_name="embedding",
            index_type="HNSW",
            metric_type="COSINE",
            params={"M": 16, "efConstruction": 200},
        )
        index_params.add_index(field_name="conv_id", index_type="INVERTED")

        self._milvus.create_collection(
            collection_name=self.episodic_collection,
            schema=schema,
            index_params=index_params,
            num_partitions=16,
        )
        try:
            self._milvus.load_collection(self.episodic_collection)
        except Exception:
            pass
        logger.info("已创建 Milvus 情景记忆 Collection: %s (user_id Partition Key + HNSW)", self.episodic_collection)

    # ── 写入 ──────────────────────────────────────────────────────────────────

    async def add_message(
        self,
        user_id: str,
        conv_id: str,
        role:    MsgRole,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """将一条消息写入工作记忆，超阈值时自动压缩。"""
        user_id = self._safe_text(user_id)
        conv_id = self._safe_text(conv_id)
        clean_metadata = {
            self._safe_text(k): self._safe_metadata_value(v)
            for k, v in (metadata or {}).items()
        }
        msg = Message(role=role, content=self._safe_text(content), metadata=clean_metadata)
        key = self._wm_key(user_id, conv_id)

        await self._redis.lpush(key, json.dumps({
            "role":      msg.role.value,
            "content":   msg.content,
            "ts":        msg.timestamp.isoformat(),
            "metadata":  msg.metadata,
        }))
        await self._redis.expire(key, 86400)  # 24h TTL

        if await self._redis.llen(key) >= self.COMPRESS_AT:
            await self._compress(user_id, conv_id)

    async def update_profile(self, user_id: str, conv_id: str) -> None:
        """
        从当前工作记忆中提炼学生学情画像并增量更新。
        使用用户级 asyncio.Lock 避免同一学生连发消息时并发覆盖旧画像。
        """
        user_id = self._safe_text(user_id)
        conv_id = self._safe_text(conv_id)
        lock = self._profile_locks.setdefault(user_id, asyncio.Lock())

        async with lock:
            messages = await self._get_working_memory(user_id, conv_id)
            if not messages:
                return

            current_profile = await self._get_profile(user_id)

            text = self._safe_text("\n".join(f"{m.role.value}: {m.content}" for m in messages[-10:]))
            profile_ctx = json.dumps(current_profile, ensure_ascii=False) if current_profile else "{}"
            prompt = f"""你是知路教育平台的学情画像分析器。请从以下辅导对话和已有学情画像中提炼或增量更新学生的长期学习画像，返回 JSON。
对话:
{text}

已有学情画像:
{profile_ctx}

返回格式（仅 JSON，不要其他文字）:
{{
  "grade_level": "学段或年级，如 高二 / 大一 / 考研",
  "target_exam": "目标考试，如 考研408 / 考研数学二 / CET-6 / 高考",
  "subjects": ["关注学科"],
  "weak_points": ["薄弱知识点或高频错因"],
  "mastered_topics": ["已理解或掌握的知识点"],
  "available_time": "每日或每周可用学习时间",
  "learning_preferences": ["学习偏好，如 喜欢类比讲解 / 需要分步启发"]
}}"""
            prompt = self._safe_text(prompt)

            try:
                resp = await self._client.messages.create(
                    model=self._model, max_tokens=512, temperature=0.0,
                    messages=[{"role": "user", "content": prompt}],
                )
                raw = extract_text_content(resp.content)
                s, e = raw.find("{"), raw.rfind("}") + 1
                profile_data = json.loads(raw[s:e])
                if not isinstance(profile_data, dict):
                    return
                profile_data["updated_at"] = datetime.now().isoformat()
                profile_data["last_conv_id"] = conv_id
                await self._save_profile(user_id, profile_data)
                logger.info("学生学情画像已更新: %s", user_id)
            except Exception as ex:
                logger.warning("更新学生学情画像失败: %s", ex)

    # ── 读取 ──────────────────────────────────────────────────────────────────

    async def get_context(self, user_id: str, conv_id: str, query: str = "") -> MemoryContext:
        """构建完整的记忆上下文。"""
        user_id = self._safe_text(user_id)
        conv_id = self._safe_text(conv_id)
        query = self._safe_text(query)

        recent = await self._get_working_memory(user_id, conv_id)
        history = await self._search_episodic(
            user_id,
            conv_id,
            query or (recent[-1].content if recent else ""),
        )
        profile = await self._get_profile(user_id)
        summary = await self._redis.get(self._summary_key(user_id, conv_id)) or ""

        return MemoryContext(
            recent_messages=recent,
            relevant_history=history,
            user_profile=profile,
            summary=summary,
        )

    # ── 压缩（防止 context 爆炸）─────────────────────────────────────────────

    async def _compress(self, user_id: str, conv_id: str) -> None:
        """
        工作记忆压缩：
          1. 用 LLM 对旧消息生成摘要
          2. 摘要合并存 Redis
          3. 旧消息摘要向量化存入 Milvus 情景记忆供跨会话检索
          4. 工作记忆只保留最近 5 条
        """
        messages = await self._get_working_memory(user_id, conv_id)
        if len(messages) < self.COMPRESS_AT:
            return

        to_compress = messages[:-5]
        keep        = messages[-5:]

        text = self._safe_text("\n".join(f"{m.role.value}: {m.content}" for m in to_compress))
        prompt = self._safe_text(
            f"用 2-3 句话总结以下教育辅导对话的关键学情（包含学科、提问主题、薄弱点、错题卡点及已达成的计划/结论）：\n{text}"
        )
        try:
            resp = await self._client.messages.create(
                model=self._model, max_tokens=256, temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            summary = self._safe_text(extract_text_content(resp.content)).strip()
        except Exception:
            summary = f"对话包含 {len(to_compress)} 条消息（摘要生成失败）"

        skey = self._summary_key(user_id, conv_id)
        old_summary = await self._redis.get(skey) or ""
        new_summary = await self._merge_summary(old_summary, summary)
        await self._redis.setex(skey, 86400, new_summary)

        await self._store_episodic(user_id, conv_id, text, summary)

        key = self._wm_key(user_id, conv_id)
        await self._redis.delete(key)
        for m in reversed(keep):
            await self._redis.lpush(key, json.dumps({
                "role": m.role.value, "content": m.content,
                "ts": m.timestamp.isoformat(), "metadata": m.metadata,
            }))
        await self._redis.expire(key, 86400)
        logger.info("工作记忆压缩完成: %s/%s，摘要 %d 字", user_id, conv_id, len(summary))

    # ── 内部辅助 ──────────────────────────────────────────────────────────────

    async def _get_working_memory(self, user_id: str, conv_id: str) -> List[Message]:
        key  = self._wm_key(user_id, conv_id)
        raws = await self._redis.lrange(key, 0, self.WORKING_MAX - 1)
        msgs = []
        for raw in reversed(raws):
            d = json.loads(raw)
            msgs.append(Message(
                role=MsgRole(d["role"]),
                content=d["content"],
                timestamp=datetime.fromisoformat(d["ts"]),
                metadata=d.get("metadata", {}),
            ))
        return msgs

    async def _search_episodic(self, user_id: str, conv_id: str, query: str) -> List[str]:
        """从 Milvus 语义检索情景记忆（优先本会话，不足则跨会话补充）。"""
        query_text = self._safe_text(query).strip()
        if not query_text:
            return []
        try:
            query_vec = await self._embedding.aembed_text(query_text)
            docs = await self._query_episodic_vectors(
                query_vec,
                user_id=user_id,
                conv_id=conv_id,
                limit=self.HISTORY_TOP_K,
            )
            if len(docs) < self.HISTORY_TOP_K:
                fallback = await self._query_episodic_vectors(
                    query_vec,
                    user_id=user_id,
                    conv_id=None,
                    limit=self.HISTORY_TOP_K,
                )
                docs.extend(fallback)
            return self._dedupe_texts(docs)[: self.HISTORY_TOP_K]
        except Exception as ex:
            logger.warning("情景记忆检索失败: %s", ex)
            return []

    async def _query_episodic_vectors(
        self,
        query_vec: List[float],
        user_id: str,
        conv_id: Optional[str],
        limit: int,
    ) -> List[str]:
        safe_uid = escape_milvus_str(self._safe_text(user_id))
        if self._use_milvus and self._milvus is not None:
            if conv_id:
                safe_cid = escape_milvus_str(self._safe_text(conv_id))
                filter_expr = f'user_id == "{safe_uid}" and conv_id == "{safe_cid}"'
            else:
                filter_expr = f'user_id == "{safe_uid}"'

            raw = await asyncio.to_thread(
                self._milvus.search,
                collection_name=self.episodic_collection,
                data=[query_vec],
                anns_field="embedding",
                filter=filter_expr,
                limit=limit,
                search_params={"metric_type": "COSINE", "params": {"ef": 64}},
                output_fields=["summary"],
            )
            return self._extract_milvus_summaries(raw)

        # 离线内存模式
        candidates = []
        for item in self._memory_episodic:
            if item["user_id"] != user_id:
                continue
            if conv_id and item["conv_id"] != conv_id:
                continue
            sim = cosine_similarity(query_vec, item["embedding"])
            candidates.append((sim, item["summary"]))
        candidates.sort(key=lambda x: x[0], reverse=True)
        return [summary for _, summary in candidates[:limit] if summary]

    async def _store_episodic(self, user_id: str, conv_id: str, text: str, summary: str) -> None:
        """将压缩后的对话摘要向量化写入 Milvus 情景记忆。"""
        try:
            user_id = self._safe_text(user_id)[:60]
            conv_id = self._safe_text(conv_id)[:60]
            text = self._safe_text(text)[:2000]
            summary = self._safe_text(summary)[:2000]
            doc_id = hashlib.md5(f"{user_id}|{conv_id}|{time.time_ns()}".encode("utf-8")).hexdigest()
            vector = await self._embedding.aembed_text(summary)

            row = {
                "id": doc_id,
                "user_id": user_id,
                "conv_id": conv_id,
                "summary": summary,
                "full_text": text,
                "ts": datetime.now().isoformat(),
                "embedding": vector,
            }
            if self._use_milvus and self._milvus is not None:
                await asyncio.to_thread(
                    self._milvus.upsert,
                    collection_name=self.episodic_collection,
                    data=[row],
                )
            else:
                self._memory_episodic.append(row)
        except Exception as ex:
            logger.warning("存储情景记忆失败: %s", ex)

    async def _save_profile(self, user_id: str, profile_data: Dict[str, Any]) -> None:
        payload = self._safe_text(json.dumps(profile_data, ensure_ascii=False))
        self._memory_profiles[user_id] = dict(profile_data)
        try:
            await self._redis.set(self._profile_key(user_id), payload)
        except Exception as ex:
            logger.warning("写入 Redis 学情画像失败（已保底写入内存）: %s", ex)

    async def _get_profile(self, user_id: str) -> Dict[str, Any]:
        """获取学生学情画像（优先 Redis 持久化 KV）。"""
        try:
            raw = await self._redis.get(self._profile_key(user_id))
            if raw:
                data = json.loads(raw)
                if isinstance(data, dict):
                    return data
        except Exception as ex:
            logger.debug("读取 Redis 学情画像失败: %s", ex)
        return dict(self._memory_profiles.get(user_id, {}))

    async def close(self) -> None:
        """关闭异步 Redis 连接。"""
        if hasattr(self._redis, "aclose"):
            await self._redis.aclose()

    def backend_info(self) -> Dict[str, Any]:
        return {
            "working_memory": "redis",
            "user_profile": "redis_kv_with_user_lock",
            "episodic_memory": "milvus" if self._use_milvus else "memory_fallback",
            "episodic_collection": self.episodic_collection,
            "partition_key": "user_id",
            "embedding": self._embedding.info(),
        }

    @staticmethod
    def _wm_key(user_id: str, conv_id: str) -> str:
        return f"wm:{user_id}:{conv_id}"

    @staticmethod
    def _summary_key(user_id: str, conv_id: str) -> str:
        return f"summary:{user_id}:{conv_id}"

    @staticmethod
    def _profile_key(user_id: str) -> str:
        return f"profile:{user_id}"

    @staticmethod
    def _safe_text(value: Any) -> str:
        """转成 Redis / Milvus 可安全处理的 UTF-8 字符串。"""
        if value is None:
            return ""
        if not isinstance(value, str):
            value = str(value)
        return value.encode("utf-8", errors="ignore").decode("utf-8")

    @classmethod
    def _safe_metadata_value(cls, value: Any) -> Any:
        """递归清洗 metadata，避免 Redis 后续读写遇到非法 UTF-8。"""
        if isinstance(value, str):
            return cls._safe_text(value)
        if isinstance(value, dict):
            return {cls._safe_text(k): cls._safe_metadata_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [cls._safe_metadata_value(v) for v in value]
        return value

    @staticmethod
    def _extract_milvus_summaries(raw_results: Any) -> List[str]:
        if not raw_results or not isinstance(raw_results, list):
            return []
        first = raw_results[0] if raw_results else []
        out: List[str] = []
        for hit in first:
            if not isinstance(hit, dict):
                continue
            entity = hit.get("entity") if isinstance(hit.get("entity"), dict) else hit
            summary = entity.get("summary")
            if isinstance(summary, str) and summary.strip():
                out.append(summary.strip())
        return out

    @staticmethod
    def _dedupe_texts(values: List[str]) -> List[str]:
        seen = set()
        deduped: List[str] = []
        for value in values:
            text = value.strip()
            if not text or text in seen:
                continue
            seen.add(text)
            deduped.append(text)
        return deduped

    async def _merge_summary(self, old_summary: str, new_summary: str) -> str:
        old_summary = self._safe_text(old_summary).strip()
        new_summary = self._safe_text(new_summary).strip()
        if not old_summary:
            return new_summary[: self.SUMMARY_MAX_CHARS]
        if not new_summary:
            return old_summary[: self.SUMMARY_MAX_CHARS]

        prompt = self._safe_text(
            f"""你是教育辅导对话摘要器。请把下面两段学习摘要合并为一段不超过 {self.SUMMARY_MAX_CHARS} 个中文字符的摘要。
保留：学生年级/目标考试、薄弱知识点、作业错因、已制定的学习计划约束与未完成问题。
只输出摘要正文，不要编号，不要解释。

旧摘要:
{old_summary}

新增摘要:
{new_summary}
"""
        )
        try:
            resp = await self._client.messages.create(
                model=self._model,
                max_tokens=256,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            merged = self._safe_text(extract_text_content(resp.content)).strip()
            if merged:
                return merged[: self.SUMMARY_MAX_CHARS]
        except Exception as ex:
            logger.warning("合并摘要失败，回退为截断拼接: %s", ex)

        merged = self._safe_text(f"{old_summary}\n{new_summary}").strip()
        return merged[-self.SUMMARY_MAX_CHARS :]
