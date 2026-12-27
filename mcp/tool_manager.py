"""
知路教育辅导平台 —— MCP 工具调用框架与 RAG 高可用治理

核心治理链路：
  1. 查询改写（Query Rewrite）—— 将学生口语化提问改写为教材术语/考点多角度子查询
  2. 多路召回（Multi-path Recall）—— 结合分层知识库进行并行向量+词法混合召回并去重
  3. LLM 重排（LLM Rerank）—— 对多路召回片段按教学相关性精准重排取 Top-K
  4. 熔断器（Circuit Breaker）—— CLOSED → OPEN → HALF_OPEN 三态熔断防雪崩
  5. 超时控制与结果缓存（Timeout + TTL Cache）—— 降低延迟并避免外部依赖拖垮主链路
  6. 降级策略（Fallback）—— 工具失败/熔断/超时时返回可控降级结果
"""
import asyncio
import hashlib
import inspect
import json
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

from anthropic import AsyncAnthropic

from core.llm_utils import extract_text_content

logger = logging.getLogger(__name__)


# ── 数据结构 ──────────────────────────────────────────────────────────────────

class CircuitState(Enum):
    CLOSED    = "closed"     # 正常
    OPEN      = "open"       # 熔断，拒绝请求
    HALF_OPEN = "half_open"  # 探测恢复


@dataclass
class ToolResult:
    success:        bool
    data:           Any
    tool_name:      str
    error:          Optional[str] = None
    cached:         bool = False
    latency_ms:     float = 0.0
    reranked:       bool = False
    rewritten_queries: List[str] = field(default_factory=list)


@dataclass
class ToolStats:
    """工具运行时统计，供 Monitor 读取。"""
    total:              int = 0
    success:            int = 0
    failed:             int = 0
    cache_hits:         int = 0
    total_latency_ms:   float = 0.0
    consecutive_fails:  int = 0

    @property
    def success_rate(self) -> float:
        return self.success / self.total if self.total else 1.0

    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / self.total if self.total else 0.0

    @property
    def cache_hit_rate(self) -> float:
        return self.cache_hits / self.total if self.total else 0.0


# ── 熔断器 ────────────────────────────────────────────────────────────────────

class CircuitBreaker:
    """三态熔断器：CLOSED → OPEN → HALF_OPEN（单探针互斥）→ CLOSED。"""

    def __init__(self, failure_threshold: int = 5, recovery_s: float = 60.0):
        self.threshold   = failure_threshold
        self.recovery_s  = recovery_s
        self.state       = CircuitState.CLOSED
        self.fail_count  = 0
        self.opened_at:  Optional[float] = None
        self._half_open_probe_in_flight = False

    def allow(self) -> bool:
        if self.state == CircuitState.CLOSED:
            return True
        if self.state == CircuitState.OPEN:
            if self.opened_at is not None and (time.monotonic() - self.opened_at >= self.recovery_s):
                self.state = CircuitState.HALF_OPEN
                self._half_open_probe_in_flight = True
                return True
            return False
        # HALF_OPEN：仅允许单探针通过，防止并发惊群打垮刚恢复的依赖
        if self._half_open_probe_in_flight:
            return False
        self._half_open_probe_in_flight = True
        return True

    def record_success(self) -> None:
        self.fail_count = 0
        self.state = CircuitState.CLOSED
        self._half_open_probe_in_flight = False

    def record_failure(self) -> None:
        self.fail_count += 1
        was_half_open = self.state == CircuitState.HALF_OPEN
        self._half_open_probe_in_flight = False
        if was_half_open or self.fail_count >= self.threshold:
            self.state     = CircuitState.OPEN
            self.opened_at = time.monotonic()
            logger.warning(f"熔断器打开（连续失败 {self.fail_count} 次，half_open={was_half_open}）")


# ── 工具定义 ──────────────────────────────────────────────────────────────────

@dataclass
class Tool:
    name:            str
    description:     str
    handler:         Callable
    schema:          Dict[str, Any]
    cache_ttl:       float = 0.0
    timeout_s:       float = 30.0
    supports_rerank: bool = False
    fallback:        Optional[Callable] = None

    stats:   ToolStats      = field(default_factory=ToolStats, init=False)
    breaker: CircuitBreaker = field(default_factory=CircuitBreaker, init=False)


# ── MCP 工具管理器 ────────────────────────────────────────────────────────────

class MCPToolManager:
    """MCP 工具调用框架与教育检索优化引擎。"""

    def __init__(self, api_key: str, base_url: Optional[str] = None, model: str = "claude-3-5-sonnet-20241022"):
        kwargs: Dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = AsyncAnthropic(**kwargs)
        self._model  = model
        self._tools: Dict[str, Tool] = {}
        self._cache: Dict[str, tuple] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool
        logger.info(f"注册工具: {tool.name}")

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    async def call(
        self,
        name: str,
        params: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
        *,
        use_cache: bool = True,
        rerank_top_k: int = 0,
    ) -> ToolResult:
        """
        调用工具，完整执行链：
          缓存检查 → 熔断检查 → 参数校验 → 执行（含超时）→ 可选重排 → 缓存写入
        """
        tool = self._tools.get(name)
        if not tool:
            return ToolResult(success=False, data=None, tool_name=name, error=f"工具不存在: {name}")

        # 客户端/LLM 参数校验失败属于输入错误，不应计入熔断器故障连坐全站用户
        try:
            self._validate_params(tool, params)
        except ValueError as val_ex:
            logger.warning(f"工具参数校验失败（不触发熔断）: {name} — {val_ex}")
            return ToolResult(success=False, data=None, tool_name=name, error=str(val_ex))

        cache_rerank_top_k = rerank_top_k if rerank_top_k > 0 and tool.supports_rerank else 0

        if use_cache and tool.cache_ttl > 0:
            cached = self._get_cache(name, params, cache_rerank_top_k)
            if cached is not None:
                cached_data, cached_reranked = cached
                tool.stats.total += 1
                tool.stats.success += 1
                tool.stats.cache_hits += 1
                return ToolResult(
                    success=True,
                    data=cached_data,
                    tool_name=name,
                    cached=True,
                    reranked=cached_reranked,
                )

        if not tool.breaker.allow():
            error = f"工具熔断中: {name}，请稍后重试"
            return await self._fallback_result(tool, params, context, error)

        t0 = time.monotonic()
        tool.stats.total += 1
        try:
            data = await asyncio.wait_for(self._run_handler(tool, params, context), timeout=tool.timeout_s)
            latency = (time.monotonic() - t0) * 1000

            tool.stats.success += 1
            tool.stats.consecutive_fails = 0
            tool.stats.total_latency_ms += latency
            tool.breaker.record_success()

            reranked = False
            if rerank_top_k > 0 and tool.supports_rerank and isinstance(data, list):
                query = params.get("query", "")
                data, reranked = await self._rerank(query, data, rerank_top_k), True

            if tool.cache_ttl > 0:
                self._set_cache(name, params, data, tool.cache_ttl, cache_rerank_top_k, reranked)

            return ToolResult(
                success=True,
                data=data,
                tool_name=name,
                latency_ms=latency,
                reranked=reranked,
            )

        except asyncio.TimeoutError:
            tool.stats.failed += 1
            tool.stats.consecutive_fails += 1
            tool.breaker.record_failure()
            logger.error(f"工具超时: {name} ({tool.timeout_s}s)")
            return await self._fallback_result(tool, params, context, "执行超时")

        except Exception as ex:
            tool.stats.failed += 1
            tool.stats.consecutive_fails += 1
            tool.breaker.record_failure()
            logger.error(f"工具异常: {name} — {ex}")
            return await self._fallback_result(tool, params, context, str(ex))

    async def _fallback_result(
        self,
        tool: Tool,
        params: Dict[str, Any],
        context: Optional[Dict[str, Any]],
        error: str,
    ) -> ToolResult:
        if tool.fallback is None:
            return ToolResult(success=False, data=None, tool_name=tool.name, error=error)
        try:
            data = tool.fallback(params, context, error)
            if asyncio.iscoroutine(data):
                data = await data
            return ToolResult(
                success=True,
                data=data,
                tool_name=tool.name,
                error=error,
            )
        except Exception as ex:
            logger.error(f"工具降级失败: {tool.name} — {ex}")
            return ToolResult(success=False, data=None, tool_name=tool.name, error=f"{error}; fallback失败: {ex}")

    async def _run_handler(
        self,
        tool: Tool,
        params: Dict[str, Any],
        context: Optional[Dict[str, Any]],
    ) -> Any:
        if inspect.iscoroutinefunction(tool.handler):
            return await tool.handler(params, context)
        result = await asyncio.to_thread(tool.handler, params, context)
        if inspect.isawaitable(result):
            return await result
        return result

    # ── 教育口语化查询改写（Query Rewrite）────────────────────────────────────

    async def rewrite_query(self, query: str, n: int = 3) -> List[str]:
        """
        将学生的口语化提问改写为 n 个规范的教材术语/考点检索子查询。

        示例：
          原始: "高数求极值老是忘看定义域怎么办"
          改写: ["导数 极值判定 定义域 易错点", "高等数学 驻点 极大值 极小值", "极值作业题高频错因"]
        """
        prompt = f"""你是在线教育知识库检索优化专家。请将下面学生的口语化提问改写为 {n} 个规范的检索子查询，用于匹配教材知识点、作业错因库、考纲指南和课程目录。
要求：补全学科术语与规范概念，每个子查询覆盖不同检索角度，尽量精炼。
原始提问: "{query}"
仅返回 JSON 字符串数组，例如: ["子查询1", "子查询2", "子查询3"]"""
        prompt = self._clean_text(prompt)
        try:
            resp = await asyncio.wait_for(
                self._client.messages.create(
                    model=self._model, max_tokens=256, temperature=0.2,
                    messages=[{"role": "user", "content": prompt}],
                ),
                timeout=10.0,
            )
            raw = extract_text_content(resp.content)
            s, e = raw.find("["), raw.rfind("]") + 1
            queries = json.loads(raw[s:e])
            cleaned = [str(q).strip() for q in queries if str(q).strip()]
            return list(dict.fromkeys([query] + cleaned))
        except Exception as ex:
            logger.warning(f"查询改写失败，使用原始查询: {ex}")
            return [query]

    async def search_with_rewrite(
        self,
        tool_name: str,
        query: str,
        top_k: int = 5,
        context: Optional[Dict[str, Any]] = None,
        layer: Optional[str] = None,
        subject: Optional[str] = None,
    ) -> ToolResult:
        """
        完整教育 RAG 检索优化链路：
          查询改写 → 分层多路并行召回 → 去重 → LLM 重排 → Top-K
        """
        sub_queries = await self.rewrite_query(query, n=3)
        logger.info(f"教育查询改写: {query!r} → {sub_queries} (layer={layer}, subject={subject})")

        recall_k = max(top_k, 5)
        tasks = []
        for q in sub_queries:
            params: Dict[str, Any] = {"query": q, "top_k": recall_k}
            if layer:
                params["layer"] = layer
            if subject:
                params["subject"] = subject
            tasks.append(self.call(tool_name, params, context, use_cache=True))
        results = await asyncio.gather(*tasks, return_exceptions=True)

        seen, merged = set(), []
        for r in results:
            if isinstance(r, ToolResult) and r.success and isinstance(r.data, list):
                for item in r.data:
                    if isinstance(item, dict):
                        dedup_basis = f"{item.get('layer', '')}|{item.get('title', '')}|{str(item.get('content', ''))[:100]}"
                    else:
                        dedup_basis = str(item)
                    key = hashlib.md5(dedup_basis.encode("utf-8")).hexdigest()
                    if key not in seen:
                        seen.add(key)
                        merged.append(item)

        if not merged:
            return ToolResult(
                success=False,
                data=[],
                tool_name=tool_name,
                error="所有子查询均无结果",
                rewritten_queries=sub_queries,
            )

        # 若全部命中均为熔断/超时降级占位条目，跳过无效的 LLM 重排
        if all(isinstance(item, dict) and item.get("fallback") is True for item in merged):
            return ToolResult(
                success=True,
                data=merged[:top_k],
                tool_name=tool_name,
                reranked=False,
                rewritten_queries=sub_queries,
            )

        reranked = await self._rerank(query, merged, top_k)
        return ToolResult(
            success=True,
            data=reranked,
            tool_name=tool_name,
            reranked=True,
            rewritten_queries=sub_queries,
        )

    # ── 结果重排（LLM Rerank）────────────────────────────────────────────────

    async def _rerank(self, query: str, items: List[Any], top_k: int) -> List[Any]:
        if len(items) <= top_k:
            return items

        items_text = "\n".join(
            f"{i}. {json.dumps(item, ensure_ascii=False)[:220]}"
            for i, item in enumerate(items)
        )
        prompt = f"""你是教育知识检索重排专家。根据学生提问，对以下召回的知识片段按教学相关性降序排列，返回索引 JSON 数组。
学生提问: "{query}"
召回片段:
{items_text}

返回格式（按相关性从高到低排列的索引列表）: [最相关的索引, ..., 最不相关的索引]
只返回 JSON 数组，不要其他文字。"""
        prompt = self._clean_text(prompt)

        try:
            resp = await asyncio.wait_for(
                self._client.messages.create(
                    model=self._model, max_tokens=256, temperature=0.0,
                    messages=[{"role": "user", "content": prompt}],
                ),
                timeout=10.0,
            )
            raw = extract_text_content(resp.content)
            s, e = raw.find("["), raw.rfind("]") + 1
            order: List[int] = json.loads(raw[s:e])
            reranked = [items[i] for i in order if isinstance(i, int) and 0 <= i < len(items)]
            if reranked:
                return reranked[:top_k]
            return items[:top_k]
        except Exception as ex:
            logger.warning(f"重排失败，返回原始顺序: {ex}")
            return items[:top_k]

    # ── 缓存 ──────────────────────────────────────────────────────────────────

    def _cache_key(self, name: str, params: Dict, rerank_top_k: int = 0) -> str:
        payload = {"params": params, "rerank_top_k": rerank_top_k}
        return f"{name}:{hashlib.md5(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()}"

    def _get_cache(self, name: str, params: Dict, rerank_top_k: int = 0) -> Optional[Tuple[Any, bool]]:
        key = self._cache_key(name, params, rerank_top_k)
        if key in self._cache:
            data, expire_at, reranked = self._cache[key]
            if time.monotonic() < expire_at:
                return data, reranked
            del self._cache[key]
        return None

    def _set_cache(
        self,
        name: str,
        params: Dict,
        data: Any,
        ttl: float,
        rerank_top_k: int = 0,
        reranked: bool = False,
    ) -> None:
        if len(self._cache) >= 5000:
            for k in list(self._cache)[:1250]:
                del self._cache[k]
        self._cache[self._cache_key(name, params, rerank_top_k)] = (data, time.monotonic() + ttl, reranked)

    # ── 参数校验 ──────────────────────────────────────────────────────────────

    _TYPE_MAP = {"string": str, "number": (int, float), "integer": int, "boolean": bool, "array": list, "object": dict}

    def _validate_params(self, tool: Tool, params: Dict[str, Any]) -> None:
        schema = tool.schema
        required = schema.get("required", [])
        properties = schema.get("properties", {})

        for field_name in required:
            if field_name not in params:
                raise ValueError(f"工具 {tool.name} 缺少必需参数: {field_name}")

        for key, value in params.items():
            if key in properties and value is not None:
                expected_type = properties[key].get("type")
                if expected_type and expected_type in self._TYPE_MAP:
                    if not isinstance(value, self._TYPE_MAP[expected_type]):
                        raise ValueError(
                            f"工具 {tool.name} 参数 {key} 类型错误: 期望 {expected_type}，实际 {type(value).__name__}"
                        )

    @staticmethod
    def _clean_text(value: Any) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            value = str(value)
        return value.encode("utf-8", errors="ignore").decode("utf-8")

    # ── 统计 ──────────────────────────────────────────────────────────────────

    def get_stats(self) -> Dict[str, Any]:
        return {
            name: {
                "total": t.stats.total,
                "success_rate": round(t.stats.success_rate, 3),
                "avg_latency_ms": round(t.stats.avg_latency_ms, 1),
                "avg_ms": round(t.stats.avg_latency_ms, 1),
                "cache_hits": t.stats.cache_hits,
                "cache_hit_rate": round(t.stats.cache_hit_rate, 3),
                "consecutive_fails": t.stats.consecutive_fails,
                "consecutive_failures": t.stats.consecutive_fails,
                "circuit_state": t.breaker.state.value,
            }
            for name, t in self._tools.items()
        }
