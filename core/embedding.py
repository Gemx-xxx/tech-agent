"""
知路教育辅导平台 —— 统一 Embedding 向量化服务

设计目标：
  1. 解耦向量数据库与 Embedding 计算：Milvus 只负责存储、索引与混合检索，
     应用层通过统一的 EmbeddingService 生成稠密语义向量。
  2. 默认对接 OpenAI 兼容 HTTP Embedding 接口（如硅基流动 / DashScope 的 BAAI/bge-m3，1024 维），
     通过纯 httpx 实现，无需引入庞大的本地 PyTorch 推理依赖。
  3. 离线/测试兜底：未配置 EMBEDDING_API_KEY 或远端异常时，自动降级为确定性 L2 归一化
     字符 n-gram 哈希向量，严格保持目标维度 dim，确保 Milvus Schema 与余弦相似度链路不中断。
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import logging
import math
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

import httpx

logger = logging.getLogger(__name__)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


class EmbeddingService:
    """
    面向中文教育场景的统一 Embedding 服务（支持同步/异步批量调用、缓存与离线降级）。
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        dim: Optional[int] = None,
        timeout_s: Optional[float] = None,
        max_cache_size: int = 2048,
    ):
        self.api_key = (
            os.getenv("EMBEDDING_API_KEY", "").strip()
            if api_key is None
            else str(api_key).strip()
        )
        self.base_url = (
            os.getenv("EMBEDDING_BASE_URL", "https://api.siliconflow.cn/v1").strip()
            if base_url is None
            else str(base_url).strip()
        ).rstrip("/")
        self.model = (
            os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3").strip()
            if model is None
            else str(model).strip()
        )
        self.dim = int(dim if dim is not None else _env_int("EMBEDDING_DIM", 1024))
        self.timeout_s = float(
            timeout_s if timeout_s is not None else _env_float("EMBEDDING_TIMEOUT_S", 15.0)
        )
        self._max_cache_size = max(64, int(max_cache_size))
        self._cache: OrderedDict[str, List[float]] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._http_limits = httpx.Limits(max_connections=32, max_keepalive_connections=16)
        self._sync_client: Optional[httpx.Client] = None
        self._async_client: Optional[httpx.AsyncClient] = None
        self.remote_calls = 0
        self.fallback_calls = 0
        self.cache_hits = 0

    def _get_sync_client(self) -> httpx.Client:
        with self._cache_lock:
            if self._sync_client is None or self._sync_client.is_closed:
                self._sync_client = httpx.Client(timeout=self.timeout_s, limits=self._http_limits)
            return self._sync_client

    def _get_async_client(self) -> httpx.AsyncClient:
        if self._async_client is None or self._async_client.is_closed:
            self._async_client = httpx.AsyncClient(timeout=self.timeout_s, limits=self._http_limits)
        return self._async_client

    def close(self) -> None:
        with self._cache_lock:
            if self._sync_client is not None and not self._sync_client.is_closed:
                self._sync_client.close()
                self._sync_client = None

    async def aclose(self) -> None:
        self.close()
        if self._async_client is not None and not self._async_client.is_closed:
            await self._async_client.aclose()
            self._async_client = None

    @property
    def remote_enabled(self) -> bool:
        return bool(self.api_key and self.base_url and self.model)

    def info(self) -> Dict[str, Any]:
        return {
            "provider": "openai_compatible_http" if self.remote_enabled else "local_hash_fallback",
            "model": self.model,
            "dim": self.dim,
            "base_url": self.base_url if self.remote_enabled else None,
            "remote_enabled": self.remote_enabled,
            "cache_size": len(self._cache),
            "cache_hits": self.cache_hits,
            "remote_calls": self.remote_calls,
            "fallback_calls": self.fallback_calls,
        }

    # ── 同步接口（供 Milvus 同步建库/检索线程调用）────────────────────────────

    def embed_text(self, text: str) -> List[float]:
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        if not texts:
            return []

        cleaned = [self._clean_text(t) for t in texts]
        results: List[Optional[List[float]]] = [None] * len(cleaned)
        missing_indices: List[int] = []
        missing_texts: List[str] = []

        with self._cache_lock:
            for idx, item in enumerate(cleaned):
                key = self._cache_key(item)
                cached = self._cache.get(key)
                if cached is not None:
                    self._cache.move_to_end(key)
                    self.cache_hits += 1
                    results[idx] = cached
                else:
                    missing_indices.append(idx)
                    missing_texts.append(item)

        if missing_texts:
            computed, used_fallback = self._compute_sync(missing_texts, batch_size=batch_size)
            # 远端模式临时降级为本地哈希向量时绝不写入缓存，避免 API 恢复后永久污染 Milvus 检索
            should_cache = not (self.remote_enabled and used_fallback)
            for idx, text_val, vec in zip(missing_indices, missing_texts, computed):
                if should_cache:
                    self._put_cache(self._cache_key(text_val), vec)
                results[idx] = vec

        return [v if v is not None else self.local_embed("", self.dim) for v in results]

    # ── 异步接口（供 FastAPI / IntentRecognizer / MemoryManager 调用）────────

    async def aembed_text(self, text: str) -> List[float]:
        vectors = await self.aembed_texts([text])
        return vectors[0]

    async def aembed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        if not texts:
            return []

        cleaned = [self._clean_text(t) for t in texts]
        results: List[Optional[List[float]]] = [None] * len(cleaned)
        missing_indices: List[int] = []
        missing_texts: List[str] = []

        with self._cache_lock:
            for idx, item in enumerate(cleaned):
                key = self._cache_key(item)
                cached = self._cache.get(key)
                if cached is not None:
                    self._cache.move_to_end(key)
                    self.cache_hits += 1
                    results[idx] = cached
                else:
                    missing_indices.append(idx)
                    missing_texts.append(item)

        if missing_texts:
            computed, used_fallback = await self._compute_async(missing_texts, batch_size=batch_size)
            should_cache = not (self.remote_enabled and used_fallback)
            for idx, text_val, vec in zip(missing_indices, missing_texts, computed):
                if should_cache:
                    self._put_cache(self._cache_key(text_val), vec)
                results[idx] = vec

        return [v if v is not None else self.local_embed("", self.dim) for v in results]

    # ── 远端调用与降级 ────────────────────────────────────────────────────────

    def _compute_sync(self, texts: List[str], batch_size: int = 32) -> Tuple[List[List[float]], bool]:
        if not self.remote_enabled:
            with self._cache_lock:
                self.fallback_calls += len(texts)
            return [self.local_embed(t, self.dim) for t in texts], True

        vectors: List[List[float]] = []
        url = f"{self.base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        try:
            client = self._get_sync_client()
            for start in range(0, len(texts), max(1, batch_size)):
                batch = texts[start : start + max(1, batch_size)]
                payload = self._build_payload(batch)
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                vectors.extend(self._parse_response(resp.json(), len(batch)))
                with self._cache_lock:
                    self.remote_calls += 1
            return vectors, False
        except Exception as ex:
            logger.warning("远端 Embedding API 调用失败，降级为本地确定性向量（不入缓存）: %s", ex)
            with self._cache_lock:
                self.fallback_calls += len(texts)
            return [self.local_embed(t, self.dim) for t in texts], True

    async def _compute_async(self, texts: List[str], batch_size: int = 32) -> Tuple[List[List[float]], bool]:
        if not self.remote_enabled:
            with self._cache_lock:
                self.fallback_calls += len(texts)
            return [self.local_embed(t, self.dim) for t in texts], True

        vectors: List[List[float]] = []
        url = f"{self.base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        try:
            client = self._get_async_client()
            for start in range(0, len(texts), max(1, batch_size)):
                batch = texts[start : start + max(1, batch_size)]
                payload = self._build_payload(batch)
                resp = await client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                vectors.extend(self._parse_response(resp.json(), len(batch)))
                with self._cache_lock:
                    self.remote_calls += 1
            return vectors, False
        except Exception as ex:
            logger.warning("远端异步 Embedding API 调用失败，降级为本地确定性向量（不入缓存）: %s", ex)
            with self._cache_lock:
                self.fallback_calls += len(texts)
            return [self.local_embed(t, self.dim) for t in texts], True

    def _build_payload(self, batch: List[str]) -> Dict[str, Any]:
        safe_batch = [t if t.strip() else " " for t in batch]
        return {
            "model": self.model,
            "input": safe_batch,
            "encoding_format": "float",
        }

    def _parse_response(self, body: Dict[str, Any], expected_count: int) -> List[List[float]]:
        data = body.get("data")
        if not isinstance(data, list) or len(data) != expected_count:
            raise ValueError(f"Embedding 响应条数异常: expected={expected_count}, got={len(data) if isinstance(data, list) else 'invalid'}")

        ordered = sorted(data, key=lambda item: item.get("index", 0))
        parsed: List[List[float]] = []
        for item in ordered:
            raw_vec = item.get("embedding")
            if not isinstance(raw_vec, list) or not raw_vec:
                raise ValueError("Embedding 响应缺少有效向量")
            parsed.append(self._align_and_normalize([float(x) for x in raw_vec], self.dim))
        return parsed

    # ── 本地确定性兜底与归一化 ────────────────────────────────────────────────

    @classmethod
    def local_embed(cls, text: str, dim: int = 1024) -> List[float]:
        """
        确定性字符 1/2/3-gram 哈希投影 + L2 归一化。
        保证中英文输入均产出精确 dim 维单位向量，兼容 Milvus COSINE 检索与离线测试。
        """
        normalized = cls._clean_text(text).lower().strip()
        vec = [0.0] * dim
        tokens = set()
        for n in (1, 2, 3):
            if len(normalized) >= n:
                tokens.update(normalized[i : i + n] for i in range(len(normalized) - n + 1))
        if not tokens:
            tokens.add(normalized or "__empty__")

        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign

        return cls._l2_normalize(vec)

    @classmethod
    def _align_and_normalize(cls, vec: List[float], dim: int) -> List[float]:
        if len(vec) > dim:
            vec = vec[:dim]
        elif len(vec) < dim:
            vec = vec + [0.0] * (dim - len(vec))
        return cls._l2_normalize(vec)

    @staticmethod
    def _l2_normalize(vec: List[float]) -> List[float]:
        norm = math.sqrt(sum(v * v for v in vec))
        if norm <= 1e-12:
            if vec:
                out = [0.0] * len(vec)
                out[0] = 1.0
                return out
            return vec
        return [v / norm for v in vec]

    def _cache_key(self, text: str) -> str:
        raw = f"{self.model}|{self.dim}|{text}"
        return hashlib.md5(raw.encode("utf-8")).hexdigest()

    def _put_cache(self, key: str, vec: List[float]) -> None:
        with self._cache_lock:
            self._cache[key] = vec
            self._cache.move_to_end(key)
            while len(self._cache) > self._max_cache_size:
                self._cache.popitem(last=False)

    @staticmethod
    def _clean_text(value: Any) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            value = str(value)
        return value.encode("utf-8", errors="ignore").decode("utf-8")


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """纯 Python 余弦相似度计算。"""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 1e-12 and nb > 1e-12 else 0.0
