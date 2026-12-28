"""
知路 Agent 教育辅导平台 — FastAPI 入口

核心主链路（由 LangGraph StateGraph 统一编排，复用全部既有核心 Service）：
  memory_read（工作记忆 + 历史摘要 + 学生学情画像）
    → intent（三路融合意图识别与教育参数提取）
    → rag（意图门控分层 RAG：Query Rewrite + Milvus 2.5 混合召回 + LLM Rerank + 熔断/Fallback）
    → router（三层路由 + Monitor 性能降权 + 复合协作检测）
    → 7 大教育专职 Agent 并行 Send 扇出（内置 ToolNode 子图 + 动态 Skills 注入） / human_approval(interrupt)
    → composer（多 Agent 融合汇总）
    → memory_write（写回分层记忆 & 异步更新学情画像）
    → Prometheus / Monitor 在线监控与路由降权闭环
    → LLM-as-Judge 120 条教育评测集回归闭环
"""
import asyncio
from dataclasses import asdict
import hmac
import json
import logging
import os
import pathlib
import sys
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Literal, Optional

_ROOT = str(pathlib.Path(__file__).parent.parent.resolve())
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import uvicorn
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, Path, Query, Request, Response, Security, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.security import APIKeyHeader
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from agents.graph.nodes import (
    build_knowledge_context as _graph_build_knowledge_context,
    drain_background_tasks as _drain_background_tasks,
    preferred_knowledge_layer as _preferred_knowledge_layer,
    should_use_knowledge as _should_use_knowledge,
)

load_dotenv()

logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO")),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

BANNER = r"""
   ╔══════════════════════════════════════╗
   ║     知路 ZhiLu Education Agent       ║
   ║   多 Agent 智能教育辅导平台  v3.0      ║
   ╚══════════════════════════════════════╝
"""

# ── 全局组件（lifespan 中初始化）─────────────────────────────────────────────
_orchestrator      = None
_memory            = None
_reflection_memory = None
_bad_case_store    = None
_tool_manager      = None
_monitor           = None
_evaluator         = None
_skill_manager     = None
_embedding_service = None
_knowledge_base    = None

# ── FastAPI 原生双级 API Key RBAC 鉴权（生产配密钥强制拦截，本地未配自动开发放行）──
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def _configured_auth_keys() -> tuple[str, str]:
    student_key = os.getenv("ZHILU_API_KEY", "").strip()
    admin_key = os.getenv("ZHILU_ADMIN_KEY", "").strip()
    return student_key, admin_key


def require_student_auth(api_key: Optional[str] = Security(_api_key_header)) -> str:
    """普通对话/检索接口鉴权：当配置 ZHILU_API_KEY 或 ZHILU_ADMIN_KEY 时强制校验。"""
    student_key, admin_key = _configured_auth_keys()
    if not student_key and not admin_key:
        return "dev_admin"
    if not api_key:
        raise HTTPException(401, "缺少 X-API-Key 认证请求头")
    if admin_key and hmac.compare_digest(api_key, admin_key):
        return "admin"
    if student_key and hmac.compare_digest(api_key, student_key):
        return "student"
    raise HTTPException(403, "无效的 X-API-Key")


def require_admin_auth(api_key: Optional[str] = Security(_api_key_header)) -> str:
    """高危管理/评测/知识库写入/审核接口鉴权：配置 ZHILU_ADMIN_KEY 时仅管理员可访问。"""
    student_key, admin_key = _configured_auth_keys()
    if not admin_key and not student_key:
        return "dev_admin"
    if not api_key:
        raise HTTPException(401, "缺少管理员 X-API-Key 认证请求头")
    if admin_key:
        if hmac.compare_digest(api_key, admin_key):
            return "admin"
        raise HTTPException(403, "需要管理员权限（ZHILU_ADMIN_KEY）")
    if student_key and hmac.compare_digest(api_key, student_key):
        return "admin"
    raise HTTPException(403, "无效的 X-API-Key")


def _resolve_kb() -> Any:
    """优先从 app.state / _knowledge_base 获取知识库实例，兼容单测直接注入 _tool_manager。"""
    kb = getattr(app.state, "kb", None) or _knowledge_base
    if kb is not None:
        return kb
    tool = _tool_manager._tools.get("knowledge_search") if _tool_manager else None
    if tool is not None and hasattr(tool.handler, "__self__"):
        return tool.handler.__self__
    return None


def _anthropic_cfg() -> Dict[str, Any]:
    key = os.getenv("ANTHROPIC_API_KEY", "")
    if not key:
        raise RuntimeError("未设置 ANTHROPIC_API_KEY")
    cfg: Dict[str, Any] = {
        "api_key": key,
        "model":   os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022").strip(),
    }
    base_url = os.getenv("ANTHROPIC_BASE_URL", "").strip()
    if base_url:
        cfg["base_url"] = base_url
    return cfg


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _orchestrator, _memory, _reflection_memory, _bad_case_store, _tool_manager, _monitor, _evaluator, _skill_manager, _embedding_service, _knowledge_base

    print(BANNER, flush=True)

    student_key, admin_key = _configured_auth_keys()
    if not student_key and not admin_key:
        logger.warning(
            "未配置 ZHILU_API_KEY / ZHILU_ADMIN_KEY，当前处于本地开发免鉴权模式；生产上线前请务必在 .env 中配置双级密钥"
        )

    from agents.agent_orchestrator import AgentOrchestrator
    from core.embedding import EmbeddingService
    from core.skill_loader import SkillManager
    from evaluation.evaluator import EndToEndEvaluator
    from mcp.knowledge_base import KnowledgeBase
    from mcp.tool_manager import MCPToolManager, Tool
    from memory.conversation_memory import MemoryManager
    from memory.reflection_memory import BadCaseStore, ReflectionMemory
    from monitor.performance_monitor import PerformanceMonitor

    cfg = _anthropic_cfg()
    logger.info(f"模型: {cfg['model']}  base_url: {cfg.get('base_url', '(官方)')}")

    _embedding_service = EmbeddingService()
    embedding_service = _embedding_service
    logger.info("Embedding 服务已就绪: %s", embedding_service.info())

    milvus_uri = os.getenv("MILVUS_URI", "http://milvus:19530")
    milvus_token = os.getenv("MILVUS_TOKEN", "")
    milvus_db = os.getenv("MILVUS_DB_NAME", "default")

    skills_dir = os.getenv("ECHOMIND_SKILLS_DIR", str(pathlib.Path(_ROOT) / "skills"))
    _skill_manager = SkillManager(
        root_dir=skills_dir,
        max_prompt_chars=int(os.getenv("ECHOMIND_SKILLS_MAX_PROMPT_CHARS", "5000")),
    )
    _skill_manager.load()

    _reflection_memory = ReflectionMemory(
        milvus_uri=milvus_uri,
        milvus_token=milvus_token,
        milvus_db=milvus_db,
        embedding_service=embedding_service,
    )
    _bad_case_store = BadCaseStore(
        store_path=os.getenv("BAD_CASE_STORE_PATH", "./data/eval/bad_cases.jsonl"),
    )

    _orchestrator = AgentOrchestrator(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
        skill_manager=_skill_manager,
        embedding_service=embedding_service,
        reflection_memory=_reflection_memory,
        bad_case_store=_bad_case_store,
    )

    _memory = MemoryManager(
        redis_url=os.getenv("REDIS_URL", "redis://redis:6379/0"),
        milvus_uri=milvus_uri,
        milvus_token=milvus_token,
        milvus_db=milvus_db,
        embedding_service=embedding_service,
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
    )

    _tool_manager = MCPToolManager(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
    )
    kb = await asyncio.to_thread(
        KnowledgeBase,
        milvus_uri=milvus_uri,
        milvus_token=milvus_token,
        milvus_db=milvus_db,
        embedding_service=embedding_service,
    )
    _knowledge_base = kb
    app.state.kb = kb
    logger.info(
        f"教育分层知识库已加载 ({kb.backend_info()['backend']}): 总计 {await kb.doc_count_async()} 个片段，分层分布={await kb.layer_stats_async()}"
    )

    def knowledge_fallback(params: Dict[str, Any], context: Optional[Dict[str, Any]], error: str):
        query = params.get("query", "")
        layer = params.get("layer", "all")
        return [{
            "title": "知识库降级结果",
            "layer": layer,
            "content": f"教育知识库暂时不可用，未能完成对“{query}”的分层检索。请结合基础学科知识先给出稳妥引导，并提示学生稍后重试。",
            "score": 0.0,
            "fallback": True,
            "error": error,
        }]

    _tool_manager.register(Tool(
        name="knowledge_search",
        description="搜索知路教育分层知识库（Milvus 2.5+ Dense HNSW + BM25 稀疏向量原生混合召回）",
        handler=kb.search_handler,
        schema={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer"},
                "layer": {"type": "string"},
                "subject": {"type": "string"},
            },
            "required": ["query"],
        },
        cache_ttl=300.0,
        timeout_s=float(os.getenv("KB_SEARCH_TIMEOUT_S", "12")),
        supports_rerank=True,
        fallback=knowledge_fallback,
    ))
    if _orchestrator is not None:
        _orchestrator.set_memory_manager(_memory)
        _orchestrator.set_rag_tool_manager(_tool_manager)

    prom_port = int(os.getenv("PROMETHEUS_PORT", "0")) or None
    _monitor = PerformanceMonitor(
        orchestrator=_orchestrator,
        tool_manager=_tool_manager,
        interval_s=float(os.getenv("MONITOR_INTERVAL", "10")),
        webhook_url=os.getenv("ALERT_WEBHOOK_URL") or None,
        prometheus_port=prom_port,
    )
    await _monitor.start()

    _evaluator = EndToEndEvaluator(
        orchestrator=_orchestrator,
        recognizer=_orchestrator._intent_recognizer,
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
        baseline_path=os.getenv("EVAL_BASELINE_PATH", "./data/eval/baseline.json"),
    )

    logger.info("知路教育辅导平台已就绪")
    yield

    await _monitor.stop()
    # 先排空托管后台异步任务（画像更新/Bad Case 落盘），再关闭 Redis/HTTP 连接防断连报错
    await _drain_background_tasks(timeout=5.0)
    if _memory is not None:
        await _memory.close()
    if _embedding_service is not None:
        await _embedding_service.aclose()
    if _orchestrator is not None and getattr(_orchestrator, "_intent_recognizer", None) is not None:
        aclose_fn = getattr(_orchestrator._intent_recognizer, "aclose", None)
        if callable(aclose_fn):
            await aclose_fn()
    logger.info("知路教育辅导平台已关闭")


# ── FastAPI ───────────────────────────────────────────────────────────────────
app = FastAPI(
    title="知路 Agent 教育辅导平台",
    description="面向在线教育场景的多 Agent 智能辅导系统（知识点答疑 / 作业辅导 / 学习计划 / 考试咨询 / 课程推荐）",
    version="3.1.0",
    lifespan=lifespan,
    docs_url="/docs",
)

_raw_cors = os.getenv("CORS_ALLOW_ORIGINS", "*").strip()
_cors_origins = [o.strip() for o in _raw_cors.split(",") if o.strip()] if _raw_cors else ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── 请求/响应模型 ─────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=8000)
    user_id: str = Field(default="student_01", min_length=1, max_length=128)
    conv_id: Optional[str] = Field(default=None, max_length=128)
    require_human_approval: bool = False
    thread_id: Optional[str] = Field(default=None, max_length=256)


class ChatResumeRequest(BaseModel):
    thread_id: str = Field(..., min_length=1, max_length=256)
    approved: bool = True
    note: str = Field(default="", max_length=1000)
    redirect_agent: Optional[str] = Field(default=None, max_length=64)


class ChatResponse(BaseModel):
    conv_id:              str
    request_id:           str = ""
    response:             str
    intent:               str
    intent_group:         str = "other"
    agent_type:           str
    agent_types:          List[str] = Field(default_factory=list)
    primary_agent:        str = ""
    supporting_agents:    List[str] = Field(default_factory=list)
    tools_used:           List[str] = Field(default_factory=list)
    routing_reason:       str = ""
    routing_confidence:   float = 0.0
    escalated:            bool
    latency_ms:           float
    knowledge_used:       bool = False
    knowledge_layer:      Optional[str] = None
    entities:             Dict[str, List[str]] = Field(default_factory=dict)
    intent_confidence:    float = 0.0
    intent_source_scores: Dict[str, float] = Field(default_factory=dict)
    graph_trace:          List[str] = Field(default_factory=list)
    interrupted:          bool = False
    interrupt_payload:    Optional[Dict[str, Any]] = None
    thread_id:            str = ""
    reflexion_retried:       bool = False
    recalled_lessons:        List[str] = Field(default_factory=list)
    reflection_lesson:       str = ""
    quality_passed:          bool = True
    security_blocked:        bool = False
    security_block_category: str = ""
    decomposed_subtasks:     List[Dict[str, Any]] = Field(default_factory=list)
    task_state:              Optional[Dict[str, Any]] = None


class FeedbackRequest(BaseModel):
    request_id:       str = ""
    conv_id:          str = ""
    user_id:          str = "student_01"
    message:          str
    assistant_reply:  str = ""
    helpful:          bool = False
    failure_reason:   str = "user_reported_off_topic"
    comment:          str = ""
    expected_intent:  Optional[str] = None
    lesson:           Optional[str] = None
    primary_agent:    Optional[str] = None
    subject:          str = "通用"


class BadCaseVerifyRequest(BaseModel):
    status:          Literal["pending", "verified", "fixed", "dismissed"] = "verified"
    expected_intent: Optional[str] = None
    lesson:          Optional[str] = None
    promote_lesson:  bool = True
    reviewer_note:   str = ""
    subject:         str = "通用"


class ToolTraceResponse(BaseModel):
    request_id: str
    found:      bool
    trace:      Dict[str, Any] = Field(default_factory=dict)


class RecentToolTracesResponse(BaseModel):
    items: List[Dict[str, Any]] = Field(default_factory=list)


# ── 路由 ──────────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    if _orchestrator is None:
        raise HTTPException(503, "服务未就绪")
    return {
        "status": "ok",
        "platform": "知路 Agent 教育辅导平台",
        "orchestration": "langgraph",
        "agents": _orchestrator.get_stats(),
    }


@app.get("/graph/mermaid", tags=["LangGraph"])
async def graph_mermaid(_role: str = Depends(require_student_auth)):
    """导出当前 LangGraph 多 Agent 编排状态图拓扑（Mermaid 格式）。"""
    if _orchestrator is None:
        raise HTTPException(503, "服务未就绪")
    return {
        "engine": "langgraph",
        "nodes": _orchestrator.get_graph_nodes(),
        "mermaid": _orchestrator.get_graph_mermaid(),
    }


@app.post("/feedback", tags=["Reflexion & BadCase"])
async def submit_feedback(body: FeedbackRequest, role: str = Depends(require_student_auth)):
    """
    用户显式反馈入口（点踩 / 纠偏）：
      - 负反馈（helpful=False）：自动关联 Tool Trace 快照并记录为 P0 Bad Case；
      - 仅管理员（或未配密钥的本地开发模式）可直接触发 IntentRecognizer.learn() 修改全局意图模板，防止普通用户投毒。
    """
    if _orchestrator is None:
        raise HTTPException(503, "服务未就绪")

    trace = _orchestrator.get_tool_trace(body.request_id) if body.request_id else None
    primary_agent = body.primary_agent or (trace.get("primary_agent") if trace else None) or "general"
    learned_intent = False
    if body.expected_intent and role in ("admin", "dev_admin"):
        from core.intent_recognizer import IntentCategory

        try:
            _orchestrator.learn_intent(body.message, IntentCategory(body.expected_intent))
            learned_intent = True
        except ValueError:
            raise HTTPException(400, f"未知的 expected_intent: {body.expected_intent}")

    if body.helpful:
        return {
            "accepted": True,
            "helpful": True,
            "learned_intent": learned_intent,
            "bad_case_id": None,
        }

    store = _bad_case_store or getattr(_orchestrator, "_bad_case_store", None)
    if store is None:
        raise HTTPException(503, "BadCaseStore 未初始化")

    rec = await store.record_case_async(
        priority="P0",
        trigger_source="user_feedback",
        failure_reason=body.failure_reason or "user_reported_off_topic",
        user_id=body.user_id,
        conv_id=body.conv_id,
        request_id=body.request_id,
        message=body.message,
        intent=trace.get("intent") if trace else None,
        primary_agent=primary_agent,
        supporting_agents=list(trace.get("supporting_agents", [])) if trace else [],
        first_draft_response=body.assistant_reply,
        fix_instruction=body.comment,
        lesson=body.lesson or "",
        graph_trace=list(trace.get("graph_trace", [])) if trace else [],
        tools_used=list(trace.get("tools_used", [])) if trace else [],
        expected_intent=body.expected_intent,
    )
    return {
        "accepted": True,
        "helpful": False,
        "bad_case_id": rec.case_id,
        "priority": rec.priority,
        "frequency": rec.frequency,
        "learned_intent": learned_intent,
    }


@app.get("/bad-cases", tags=["Reflexion & BadCase"])
async def list_bad_cases(
    priority: Optional[str] = None,
    status: Optional[str] = None,
    failure_reason: Optional[str] = None,
    limit: int = Query(default=50, ge=1, le=200),
    _role: str = Depends(require_admin_auth),
):
    """查询收集到的 Bad Case 草稿/回归池与按原因聚合统计。"""
    store = _bad_case_store or (getattr(_orchestrator, "_bad_case_store", None) if _orchestrator else None)
    if store is None:
        raise HTTPException(503, "BadCaseStore 未初始化")
    return {
        "stats": store.stats(),
        "items": store.list_cases(
            priority=priority,
            status=status,
            failure_reason=failure_reason,
            limit=limit,
        ),
    }


@app.post("/bad-cases/{case_id}/verify", tags=["Reflexion & BadCase"])
async def verify_bad_case(
    case_id: str,
    body: BadCaseVerifyRequest,
    _role: str = Depends(require_admin_auth),
):
    """
    教研/开发审核单条 Bad Case：
      - 更新审核状态（verified / fixed / dismissed）与期望意图（异步非阻塞写盘）；
      - 可选将审核通过的 lesson 晋升写入 ReflectionMemory（verified=True），并返回完整更新后 record。
    """
    store = _bad_case_store or (getattr(_orchestrator, "_bad_case_store", None) if _orchestrator else None)
    if store is None:
        raise HTTPException(503, "BadCaseStore 未初始化")

    rec = await store.verify_case_async(
        case_id,
        status=body.status,
        expected_intent=body.expected_intent,
        lesson=body.lesson,
        reviewer_note=body.reviewer_note,
    )
    if rec is None:
        raise HTTPException(404, f"Bad Case 不存在: {case_id}")

    learned_intent = False
    if body.expected_intent and _orchestrator is not None:
        from core.intent_recognizer import IntentCategory

        try:
            _orchestrator.learn_intent(rec.message, IntentCategory(body.expected_intent))
            learned_intent = True
        except ValueError:
            raise HTTPException(400, f"未知的 expected_intent: {body.expected_intent}")

    promoted_lesson_id = None
    reflection_mem = _reflection_memory or (
        getattr(_orchestrator, "_reflection_memory", None) if _orchestrator else None
    )
    if (
        body.promote_lesson
        and body.status in ("verified", "fixed")
        and reflection_mem is not None
        and rec.lesson
    ):
        saved = await reflection_mem.save_lesson_async(
            agent_type=rec.primary_agent or "general",
            subject=body.subject or "通用",
            query_pattern=rec.message,
            failure_reason=rec.failure_reason,
            lesson=rec.lesson,
            verified=True,
        )
        if saved is not None:
            promoted_lesson_id = saved.lesson_id

    return {
        "case_id": rec.case_id,
        "status": rec.status,
        "learned_intent": learned_intent,
        "promoted_lesson_id": promoted_lesson_id,
        "lesson": rec.lesson,
        "record": asdict(rec),
    }


@app.get("/reflections", tags=["Reflexion & BadCase"])
async def list_reflections(
    agent_type: Optional[str] = None,
    limit: int = Query(default=50, ge=1, le=200),
    _role: str = Depends(require_admin_auth),
):
    """查询跨会话 Reflexion 反思经验库（异步放线程池执行，避免阻塞事件循环）。"""
    reflection_mem = _reflection_memory or (
        getattr(_orchestrator, "_reflection_memory", None) if _orchestrator else None
    )
    if reflection_mem is None:
        raise HTTPException(503, "ReflectionMemory 未初始化")
    backend_info = (
        await reflection_mem.backend_info_async()
        if hasattr(reflection_mem, "backend_info_async")
        else await asyncio.to_thread(reflection_mem.backend_info)
    )
    items = (
        await reflection_mem.list_lessons_async(agent_type=agent_type, limit=limit)
        if hasattr(reflection_mem, "list_lessons_async")
        else await asyncio.to_thread(reflection_mem.list_lessons, agent_type, limit)
    )
    return {
        "backend": backend_info,
        "items": items,
    }


@app.get("/skills", tags=["Skills"])
async def skills_summary(_role: str = Depends(require_student_auth)):
    if _skill_manager is None:
        raise HTTPException(503, "Skills 未初始化")
    return _skill_manager.summary()


@app.post("/skills/reload", tags=["Skills"])
async def reload_skills(_role: str = Depends(require_admin_auth)):
    if _skill_manager is None:
        raise HTTPException(503, "Skills 未初始化")
    await asyncio.to_thread(_skill_manager.reload)
    if _orchestrator is not None:
        _orchestrator.set_skill_manager(_skill_manager)
    return _skill_manager.summary()


def _result_to_chat_response(conv_id: str, result: Any) -> ChatResponse:
    return ChatResponse(
        conv_id=conv_id,
        request_id=result.request_id,
        response=result.response,
        intent=result.intent.value if result.intent else "other",
        intent_group=result.intent_group or "other",
        agent_type=result.agent_type.value,
        agent_types=[agent_type.value for agent_type in result.agent_types],
        primary_agent=result.primary_agent.value if result.primary_agent else result.agent_type.value,
        supporting_agents=[agent_type.value for agent_type in result.supporting_agents],
        tools_used=result.tools_used,
        routing_reason=result.routing_reason,
        routing_confidence=result.routing_confidence,
        escalated=result.escalated,
        latency_ms=round(result.latency_ms, 1),
        knowledge_used=result.knowledge_used or ("search_knowledge_base" in result.tools_used),
        knowledge_layer=result.knowledge_layer,
        entities=result.entities,
        intent_confidence=round(result.intent_confidence, 4),
        intent_source_scores=result.intent_source_scores,
        graph_trace=result.graph_trace,
        interrupted=result.interrupted,
        interrupt_payload=result.interrupt_payload,
        thread_id=result.thread_id,
        reflexion_retried=result.reflexion_retried,
        recalled_lessons=result.recalled_lessons,
        reflection_lesson=result.reflection_lesson,
        quality_passed=result.quality_passed,
        security_blocked=result.security_blocked,
        security_block_category=result.security_block_category,
        decomposed_subtasks=result.decomposed_subtasks,
        task_state=result.task_state or None,
    )


_SAFE_ID_PATTERN = r"^[A-Za-z0-9_.\-]+$"


@app.get("/task-state/{conv_id}", tags=["Task State"])
async def get_session_task_state(
    conv_id: str = Path(..., min_length=1, max_length=128, pattern=_SAFE_ID_PATTERN),
    user_id: str = Query(default="student_01", min_length=1, max_length=128, pattern=_SAFE_ID_PATTERN),
    _role: str = Depends(require_student_auth),
):
    """确定性直读指定会话的跨轮结构化任务状态（Context Engineering 第二层）。"""
    if _memory is None:
        raise HTTPException(503, "记忆服务未就绪")
    state = await _memory.get_task_state(user_id, conv_id)
    return {
        "user_id": user_id,
        "conv_id": conv_id,
        "found": bool(state),
        "task_state": state or None,
    }


@app.delete("/task-state/{conv_id}", tags=["Task State"])
async def reset_session_task_state(
    conv_id: str = Path(..., min_length=1, max_length=128, pattern=_SAFE_ID_PATTERN),
    user_id: str = Query(default="student_01", min_length=1, max_length=128, pattern=_SAFE_ID_PATTERN),
    _role: str = Depends(require_student_auth),
):
    """手动清空/重置指定会话的跨轮任务状态（开启新学习目标；Redis 删除失败明确返回 503）。"""
    if _memory is None:
        raise HTTPException(503, "记忆服务未就绪")
    cleared = await _memory.clear_task_state(user_id, conv_id)
    if not cleared:
        raise HTTPException(503, "重置任务状态失败，请稍后重试")
    return {
        "user_id": user_id,
        "conv_id": conv_id,
        "cleared": True,
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, _role: str = Depends(require_student_auth)):
    """
    教育辅导主对话接口（LangGraph 全链路状态图）：
      memory_read → intent → rag → router → 7 大专职 Agent / human_approval(interrupt) → composer → memory_write
    """
    if _orchestrator is None or _memory is None:
        raise HTTPException(503, "服务未就绪")

    from agents.agent_orchestrator import Request as OrcReq

    conv_id = req.conv_id or str(uuid.uuid4())
    orch_req = OrcReq(
        message=req.message,
        user_id=req.user_id,
        conv_id=conv_id,
        require_human_approval=req.require_human_approval,
        thread_id=req.thread_id,
    )

    result = await _orchestrator.run(orch_req, use_memory=True, use_rag=True)
    if _monitor is not None:
        _monitor.record_request(result.agent_type.value, result.latency_ms)
    return _result_to_chat_response(conv_id, result)


@app.post("/chat/resume", response_model=ChatResponse, tags=["LangGraph"])
async def chat_resume(body: ChatResumeRequest, _role: str = Depends(require_admin_auth)):
    """恢复被 LangGraph human_approval(interrupt) 暂停的人工升级审批检查点。"""
    if _orchestrator is None:
        raise HTTPException(503, "服务未就绪")

    decision: Dict[str, Any] = {
        "approved": body.approved,
        "note": body.note,
    }
    if body.redirect_agent:
        decision["redirect_agent"] = body.redirect_agent

    result = await _orchestrator.resume(body.thread_id, decision)
    conv_id = body.thread_id.split(":", 1)[0] if ":" in body.thread_id else body.thread_id
    return _result_to_chat_response(conv_id, result)


@app.post("/chat/stream", tags=["LangGraph"])
async def chat_stream(
    req: ChatRequest,
    request: Request,
    _role: str = Depends(require_student_auth),
):
    """基于 LangGraph astream(updates) 的 SSE 节点进度与最终回复流式接口（含断连检测与流中错误帧）。"""
    if _orchestrator is None or _memory is None:
        raise HTTPException(503, "服务未就绪")

    from agents.agent_orchestrator import Request as OrcReq

    conv_id = req.conv_id or str(uuid.uuid4())
    orch_req = OrcReq(
        message=req.message,
        user_id=req.user_id,
        conv_id=conv_id,
        require_human_approval=req.require_human_approval,
        thread_id=req.thread_id,
    )

    async def event_generator():
        try:
            async for evt in _orchestrator.astream_events(orch_req, use_memory=True, use_rag=True):
                if await request.is_disconnected():
                    logger.info("SSE 客户端已断开连接，终止流式推送: conv_id=%s", conv_id)
                    break
                if evt.get("event") == "final":
                    chat_resp = _result_to_chat_response(conv_id, evt["result"])
                    if _monitor is not None:
                        _monitor.record_request(chat_resp.agent_type, chat_resp.latency_ms)
                    payload = {"event": "final", "data": chat_resp.model_dump()}
                else:
                    payload = evt
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        except asyncio.CancelledError:
            logger.info("SSE 流式任务已取消: conv_id=%s", conv_id)
            raise
        except Exception as ex:
            logger.exception("SSE 流式推送异常: %s", ex)
            err_payload = {"event": "error", "message": str(ex)}
            yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


async def _build_knowledge_context(
    message: str,
    intent=None,
    layer: Optional[str] = None,
    subject: Optional[str] = None,
    top_k: int = 3,
) -> tuple[str, bool]:
    """意图门控分层 RAG（委托给 agents.graph.nodes.build_knowledge_context）。"""
    return await _graph_build_knowledge_context(
        tool_manager=_tool_manager,
        message=message,
        intent=intent,
        layer=layer,
        subject=subject,
        top_k=top_k,
    )


@app.get("/monitor")
async def monitor_summary(_role: str = Depends(require_admin_auth)):
    if _monitor is None:
        raise HTTPException(503, "服务未就绪")
    return _monitor.summary()


@app.get("/trace/tool/{request_id}", response_model=ToolTraceResponse)
async def get_tool_trace(request_id: str, _role: str = Depends(require_admin_auth)):
    if _orchestrator is None:
        raise HTTPException(503, "服务未就绪")
    trace = _orchestrator.get_tool_trace(request_id)
    return ToolTraceResponse(
        request_id=request_id,
        found=trace is not None,
        trace=trace or {},
    )


@app.get("/trace/tools", response_model=RecentToolTracesResponse)
async def list_recent_tool_traces(
    limit: int = Query(default=20, ge=1, le=200),
    _role: str = Depends(require_admin_auth),
):
    if _orchestrator is None:
        raise HTTPException(503, "服务未就绪")
    return RecentToolTracesResponse(items=_orchestrator.get_recent_tool_traces(limit=limit))


@app.get("/metrics")
async def prometheus_metrics(_role: str = Depends(require_admin_auth)):
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/search")
async def search(
    query: str = Query(..., min_length=1, max_length=1000),
    top_k: int = Query(default=5, ge=1, le=20),
    layer: Optional[str] = None,
    subject: Optional[str] = None,
    _role: str = Depends(require_student_auth),
):
    """教育 RAG 检索接口：查询改写 → 分层多路混合召回 → LLM 重排 → Top-K。"""
    if _tool_manager is None:
        raise HTTPException(503, "服务未就绪")
    result = await _tool_manager.search_with_rewrite(
        "knowledge_search",
        query,
        top_k=top_k,
        layer=layer,
        subject=subject,
    )
    return {
        "query": query,
        "layer": layer or "all",
        "subject": subject,
        "rewritten_queries": result.rewritten_queries,
        "results": result.data,
        "reranked": result.reranked,
    }


class DocInput(BaseModel):
    title:   str
    content: str
    layer:   str = "textbook"
    subject: str = "通用"


class BatchDocInput(BaseModel):
    documents: List[DocInput]


class EvalIntentInput(BaseModel):
    message:         str
    expected_intent: str
    context:         Optional[Dict[str, Any]] = None


class EvalDialogInput(BaseModel):
    question: Optional[str] = None
    turns:    Optional[List[str]] = None
    user_id:  Optional[str] = None
    conv_id:  Optional[str] = None


class EvalRunInput(BaseModel):
    intent_cases: Optional[List[EvalIntentInput]] = None
    dialog_cases: Optional[List[EvalDialogInput]] = None
    sample_size:  Optional[int] = Field(
        default=None,
        description="可选抽样条数（例如 15 用于快速抽检；不传则运行完整 120 条内置评测集）",
    )
    promote_baseline: Optional[bool] = Field(
        default=None,
        description="基线更新策略：None=仅无退化且达标时自动更新，True=人工强制晋升，False=仅试跑不覆写基线",
    )


_ALLOWED_UPLOAD_EXTS = {".txt", ".md", ".markdown", ".json"}
_MAX_UPLOAD_BYTES = 10 * 1024 * 1024
_MAX_UPLOAD_DOCS = 500
_DOC_LIST_ADAPTER = TypeAdapter(List[DocInput])


@app.post("/knowledge/add", tags=["知识库"])
async def add_knowledge(
    body: BatchDocInput,
    _role: str = Depends(require_admin_auth),
):
    kb = _resolve_kb()
    if kb is None:
        raise HTTPException(503, "知识库未初始化")
    if len(body.documents) > _MAX_UPLOAD_DOCS:
        raise HTTPException(400, f"单次最多导入 {_MAX_UPLOAD_DOCS} 条文档")
    count = await kb.add_documents_async([
        {"title": d.title, "content": d.content, "layer": d.layer, "subject": d.subject}
        for d in body.documents
    ])
    total = await kb.doc_count_async()
    layers = await kb.layer_stats_async()
    return {
        "message": f"成功导入 {count} 个教育文档片段",
        "added_chunks": count,
        "total_chunks": total,
        "layers": layers,
    }


@app.post("/knowledge/upload", tags=["知识库"])
async def upload_knowledge(
    file: UploadFile = File(...),
    layer: str = "textbook",
    subject: str = "通用",
    _role: str = Depends(require_admin_auth),
):
    kb = _resolve_kb()
    if kb is None:
        raise HTTPException(503, "知识库未初始化")

    filename = os.path.basename(file.filename or "unknown.txt")
    ext = pathlib.Path(filename).suffix.lower()
    if ext not in _ALLOWED_UPLOAD_EXTS:
        raise HTTPException(400, f"仅支持 {', '.join(sorted(_ALLOWED_UPLOAD_EXTS))} 格式文件")

    # 分块流式读取，一旦超 10MB 立即拒绝，防止整文件读入内存导致 OOM
    chunks: List[bytes] = []
    total_bytes = 0
    while True:
        chunk = await file.read(64 * 1024)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > _MAX_UPLOAD_BYTES:
            raise HTTPException(413, "文件大小超过 10MB 限制")
        chunks.append(chunk)
    content = b"".join(chunks)

    text = content.decode("utf-8", errors="ignore")

    if ext == ".json":
        import json as _json
        try:
            raw_docs = _json.loads(text)
        except _json.JSONDecodeError as e:
            raise HTTPException(400, f"JSON 解析失败: {e}")
        if not isinstance(raw_docs, list):
            raise HTTPException(400, "JSON 文件应为数组格式: [{title, content, layer?, subject?}, ...]")
        if len(raw_docs) > _MAX_UPLOAD_DOCS:
            raise HTTPException(400, f"单次 JSON 上传最多包含 {_MAX_UPLOAD_DOCS} 条文档")
        try:
            validated_docs = _DOC_LIST_ADAPTER.validate_python(raw_docs)
        except ValidationError as ve:
            raise HTTPException(400, f"JSON 文档字段校验失败: {ve.errors()[0].get('msg', '格式非法')}")
        docs = [
            {
                "title": d.title,
                "content": d.content,
                "layer": d.layer or layer,
                "subject": d.subject or subject,
            }
            for d in validated_docs
        ]
    else:
        title = filename.rsplit(".", 1)[0] if "." in filename else filename
        docs = [{"title": title, "content": text, "layer": layer, "subject": subject}]

    count = await kb.add_documents_async(docs)
    total = await kb.doc_count_async()
    layers = await kb.layer_stats_async()
    return {
        "message": f"文件 {filename} 导入成功",
        "added_chunks": count,
        "total_chunks": total,
        "layers": layers,
    }


@app.get("/knowledge/stats", tags=["知识库"])
async def knowledge_stats(_role: str = Depends(require_student_auth)):
    kb = _resolve_kb()
    if kb is None:
        raise HTTPException(503, "知识库未初始化")
    return {
        "total_chunks": await kb.doc_count_async(),
        "layers": await kb.layer_stats_async(),
        "backend": kb.backend_info(),
    }


@app.post("/eval/run")
async def run_eval(
    body: Optional[EvalRunInput] = None,
    _role: str = Depends(require_admin_auth),
):
    """运行教育评测集（内置 120 条用例，支持 sample_size 快速抽检），返回 LLM-as-Judge 评测报告与基线回归检测。"""
    if _evaluator is None:
        raise HTTPException(503, "服务未就绪")
    from evaluation.evaluator import DEFAULT_DIALOG_CASES, DEFAULT_INTENT_CASES, IntentTestCase

    if body and body.intent_cases is not None:
        intent_cases = [
            IntentTestCase(
                message=c.message,
                expected_intent=c.expected_intent,
                context=c.context,
            )
            for c in body.intent_cases
        ]
    else:
        intent_cases = list(DEFAULT_INTENT_CASES)

    if body and body.dialog_cases is not None:
        dialog_cases = [c.model_dump(exclude_none=True) for c in body.dialog_cases]
    else:
        dialog_cases = list(DEFAULT_DIALOG_CASES)

    is_sampled = bool(body and body.sample_size and body.sample_size > 0)
    if is_sampled:
        assert body is not None and body.sample_size is not None
        n_dialog = max(1, min(len(dialog_cases), body.sample_size // 4 or 1))
        n_intent = max(1, min(len(intent_cases), body.sample_size - n_dialog))
        intent_cases = intent_cases[:n_intent]
        dialog_cases = dialog_cases[:n_dialog]

    report = await _evaluator.run(
        intent_cases=intent_cases,
        dialog_cases=dialog_cases,
        promote_baseline=body.promote_baseline if body else None,
        is_full_suite=not is_sampled,
    )
    return {
        "dataset_size":     len(DEFAULT_INTENT_CASES) + len(DEFAULT_DIALOG_CASES),
        "pass_rate":        report.pass_rate,
        "total":            report.total,
        "passed":           report.passed,
        "avg_scores":       report.avg_scores,
        "regressions":      report.regressions,
        "recommendations":  report.recommendations,
        "baseline_updated": report.baseline_updated,
        "history_file":     report.history_file,
        "results": [
            {
                "test_id":  r.get("test_id") if isinstance(r, dict) else r.test_id,
                "passed":   r.get("passed") if isinstance(r, dict) else r.passed,
                "scores":   r.get("scores") if isinstance(r, dict) else r.scores,
                "detail":   r.get("detail") if isinstance(r, dict) else r.detail,
                "metadata": r.get("metadata") if isinstance(r, dict) else r.metadata,
            }
            for r in report.results
        ],
    }


@app.post("/eval/baseline/promote", tags=["评测与基线"])
async def promote_eval_baseline(_role: str = Depends(require_admin_auth)):
    """人工确认后，将最近一次评测报告显式晋升归档为新基线（baseline.json）。"""
    if _evaluator is None:
        raise HTTPException(503, "服务未就绪")
    report = await asyncio.to_thread(_evaluator.promote_latest_as_baseline)
    if report is None:
        raise HTTPException(400, "暂无可晋升的评测记录，请先调用 POST /eval/run")
    return {
        "promoted": True,
        "timestamp": report.timestamp,
        "pass_rate": report.pass_rate,
        "avg_scores": report.avg_scores,
        "history_file": report.history_file,
    }


# ── 交互式 CLI ────────────────────────────────────────────────────────────────
async def _cli():
    print(BANNER)
    print("知路教育辅导平台 CLI — 输入 quit 退出\n")

    from agents.agent_orchestrator import AgentOrchestrator, Request
    from core.embedding import EmbeddingService
    from core.skill_loader import SkillManager
    from memory.conversation_memory import MemoryManager, MsgRole

    cfg = _anthropic_cfg()
    embedding_service = EmbeddingService()
    skill_manager = SkillManager(
        root_dir=os.getenv("ECHOMIND_SKILLS_DIR", str(pathlib.Path(_ROOT) / "skills")),
        max_prompt_chars=int(os.getenv("ECHOMIND_SKILLS_MAX_PROMPT_CHARS", "5000")),
    )
    skill_manager.load()
    orch = AgentOrchestrator(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
        skill_manager=skill_manager,
        embedding_service=embedding_service,
    )
    mem = MemoryManager(
        redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        milvus_uri=os.getenv("MILVUS_URI", "http://localhost:19530"),
        milvus_token=os.getenv("MILVUS_TOKEN", ""),
        milvus_db=os.getenv("MILVUS_DB_NAME", "default"),
        embedding_service=embedding_service,
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
    )
    orch.set_memory_manager(mem)

    user_id, conv_id = "cli_student", str(uuid.uuid4())

    while True:
        try:
            msg = (await asyncio.to_thread(input, "学生: ")).strip()
        except (EOFError, KeyboardInterrupt):
            print("\n祝学习进步，再见！")
            break
        if not msg or msg.lower() in ("quit", "exit", "退出"):
            print("祝学习进步，再见！")
            break

        req = Request(message=msg, user_id=user_id, conv_id=conv_id)
        result = await orch.run(req, use_memory=True, use_rag=False)

        print(f"\n知路 [{result.agent_type.value}]: {result.response}\n")

    await mem.close()


if __name__ == "__main__":
    if "--cli" in sys.argv:
        asyncio.run(_cli())
    else:
        uvicorn.run(
            "api.main:app",
            host=os.getenv("API_HOST", "0.0.0.0"),
            port=int(os.getenv("API_PORT", "8000")),
            reload=os.getenv("APP_ENV") == "development",
        )
