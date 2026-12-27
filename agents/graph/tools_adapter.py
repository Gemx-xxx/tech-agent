"""
AgentToolSpec -> LangChain StructuredTool 适配器与白名单安全执行包装

核心能力：
  1. 复用 agents/tools.py 全部 14 个教育专职工具与共享 RAG 工具（mcp/tool_manager.py）
  2. 为每个 Agent 白名单动态构建带 Pydantic 严格 Schema（extra="forbid"）的 StructuredTool
  3. 通过 ContextVar 透传当前 Request 与 Tool Trace 收集器，不污染 LLM 可见参数 Schema
  4. 提供与 LangGraph ToolNode 无缝对接的工具执行闭环，保留耗时、缓存、重排与错误轨迹
"""
from __future__ import annotations

import contextvars
import inspect
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Type

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field, create_model

from agents.tools import AgentToolSpec

logger = logging.getLogger(__name__)


@dataclass
class ToolExecutionContext:
    """单次 Agent 子图执行期间绑定在 ContextVar 中的工具上下文。"""

    request: Any
    agent_type: str
    tools_used: List[str] = field(default_factory=list)
    tool_traces: List[Dict[str, Any]] = field(default_factory=list)
    tool_use_ids: Dict[str, List[str]] = field(default_factory=dict)


_CURRENT_TOOL_CTX: contextvars.ContextVar[Optional[ToolExecutionContext]] = contextvars.ContextVar(
    "zhilu_langgraph_tool_ctx",
    default=None,
)


def set_tool_execution_context(ctx: ToolExecutionContext) -> contextvars.Token:
    return _CURRENT_TOOL_CTX.set(ctx)


def reset_tool_execution_context(token: contextvars.Token) -> None:
    _CURRENT_TOOL_CTX.reset(token)


def get_tool_execution_context() -> Optional[ToolExecutionContext]:
    return _CURRENT_TOOL_CTX.get()


def validate_tool_input(spec: AgentToolSpec, args: Any) -> None:
    """严格按 AgentToolSpec.input_schema 校验工具入参（与原 BaseAgent 规则一致）。"""
    if not isinstance(args, dict):
        raise ValueError("工具参数必须是 JSON 对象")
    schema = spec.input_schema
    for field_name in schema.get("required", []):
        if field_name not in args:
            raise ValueError(f"缺少必需参数: {field_name}")
    properties = schema.get("properties", {})
    unknown = set(args) - set(properties)
    if unknown and schema.get("additionalProperties") is False:
        raise ValueError(f"不允许的工具参数: {', '.join(sorted(unknown))}")
    type_map = {"string": str, "number": (int, float), "integer": int, "boolean": bool}
    for key, value in args.items():
        expected = properties.get(key, {}).get("type")
        if expected in type_map:
            # Python 中 bool 是 int 的子类，integer/number 需排除 bool
            if expected in ("integer", "number") and isinstance(value, bool):
                raise ValueError(f"参数 {key} 类型错误，期望 {expected}")
            if not isinstance(value, type_map[expected]):
                raise ValueError(f"参数 {key} 类型错误，期望 {expected}")


_ARGS_MODEL_CACHE: Dict[str, Type[BaseModel]] = {}


def _build_args_model(spec: AgentToolSpec) -> Type[BaseModel]:
    """根据 AgentToolSpec.input_schema 缓存生成 Pydantic 参数模型，避免每轮请求重复 create_model 泄漏类对象。"""
    schema = spec.input_schema or {}
    cache_key = f"{spec.name}|{json.dumps(schema, sort_keys=True, ensure_ascii=False)}"
    cached = _ARGS_MODEL_CACHE.get(cache_key)
    if cached is not None:
        return cached

    properties = schema.get("properties", {})
    required_set = set(schema.get("required", []))
    py_type_map: Dict[str, Any] = {
        "string": str,
        "integer": int,
        "number": float,
        "boolean": bool,
        "object": Dict[str, Any],
        "array": List[Any],
    }

    fields: Dict[str, Tuple[Any, Any]] = {}
    for prop_name, prop_meta in properties.items():
        py_type = py_type_map.get(prop_meta.get("type", "string"), Any)
        desc = prop_meta.get("description", "")
        if prop_name in required_set:
            fields[prop_name] = (py_type, Field(..., description=desc))
        else:
            fields[prop_name] = (Optional[py_type], Field(default=None, description=desc))

    extra_mode = "forbid" if schema.get("additionalProperties") is False else "allow"
    model_name = f"ToolArgs_{spec.name}"
    model = create_model(
        model_name,
        __config__=ConfigDict(extra=extra_mode),
        **fields,
    )
    _ARGS_MODEL_CACHE[cache_key] = model
    return model


def spec_to_langchain_tool(spec: AgentToolSpec) -> StructuredTool:
    """将单个 AgentToolSpec 包装为带轨迹埋点与 Schema 校验的 LangChain StructuredTool。"""
    args_schema = _build_args_model(spec)

    async def _acall(**kwargs: Any) -> str:
        # 过滤 Pydantic 可选参数的 None，保持与原生 JSON Schema 行为一致
        cleaned_args = {k: v for k, v in kwargs.items() if v is not None}
        ctx = get_tool_execution_context()
        req = ctx.request if ctx is not None else None
        agent_type = ctx.agent_type if ctx is not None else "unknown"

        tool_use_id = ""
        if ctx is not None:
            id_queue = ctx.tool_use_ids.get(spec.name)
            if id_queue:
                tool_use_id = id_queue.pop(0)

        t0 = time.monotonic()
        call_success = True
        result_success: Optional[bool] = None
        error_text = ""

        try:
            validate_tool_input(spec, cleaned_args)
            result = spec.handler(req, cleaned_args)
            if inspect.isawaitable(result):
                result = await result
            if ctx is not None:
                ctx.tools_used.append(spec.name)
            if isinstance(result, dict) and "success" in result:
                result_success = bool(result.get("success"))
        except Exception as ex:
            call_success = False
            error_text = str(ex)
            logger.warning("LangGraph 工具 %s 执行失败: %s", spec.name, ex)
            result = {"success": False, "error": error_text}

        latency_ms = (time.monotonic() - t0) * 1000
        if not error_text and isinstance(result, dict):
            error_text = str(result.get("error", "") or "")

        if ctx is not None:
            ctx.tool_traces.append(
                {
                    "agent_type": agent_type,
                    "tool_name": spec.name,
                    "tool_use_id": tool_use_id,
                    "input": dict(cleaned_args),
                    "success": call_success,
                    "result_success": result_success,
                    "latency_ms": round(latency_ms, 1),
                    "cached": bool(result.get("cached")) if isinstance(result, dict) else False,
                    "reranked": bool(result.get("reranked")) if isinstance(result, dict) else False,
                    "error": error_text,
                }
            )

        return json.dumps(result, ensure_ascii=False)

    return StructuredTool.from_function(
        coroutine=_acall,
        name=spec.name,
        description=spec.description,
        args_schema=args_schema,
    )


def build_langchain_tools(tool_specs: Dict[str, AgentToolSpec]) -> List[StructuredTool]:
    """将 Agent 的工具白名单字典批量转为 LangChain StructuredTool 列表。"""
    return [spec_to_langchain_tool(spec) for spec in tool_specs.values()]
