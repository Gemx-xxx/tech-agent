"""
知路 Agent 教育辅导平台 — FastAPI 入口

核心主链路：
  记忆读取（工作记忆 + 历史摘要 + 学生学情画像）
    → 三路融合意图识别与教育参数提取
    → 意图门控分层 RAG（Query Rewrite + 多路混合召回 + LLM Rerank + 熔断/Fallback）
    → 7 大教育专职 Agent 路由与并行协同编排 + 动态 Skills 注入
    → 写回分层记忆 & 异步更新学情画像
    → Prometheus / Monitor 在线监控与路由降权闭环
    → LLM-as-Judge 120 条教育评测集回归闭环
"""
import asyncio
import logging
import os
import pathlib
import sys
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

_ROOT = str(pathlib.Path(__file__).parent.parent.resolve())
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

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
_orchestrator  = None
_memory        = None
_tool_manager  = None
_monitor       = None
_evaluator     = None
_skill_manager = None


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
    global _orchestrator, _memory, _tool_manager, _monitor, _evaluator, _skill_manager

    print(BANNER, flush=True)

    from agents.agent_orchestrator import AgentOrchestrator, build_shared_rag_tools
    from core.embedding import EmbeddingService
    from core.intent_recognizer import IntentRecognizer
    from core.skill_loader import SkillManager
    from evaluation.evaluator import EndToEndEvaluator
    from mcp.knowledge_base import KnowledgeBase
    from mcp.tool_manager import MCPToolManager, Tool
    from memory.conversation_memory import MemoryManager
    from monitor.performance_monitor import PerformanceMonitor

    cfg = _anthropic_cfg()
    logger.info(f"模型: {cfg['model']}  base_url: {cfg.get('base_url', '(官方)')}")

    embedding_service = EmbeddingService()
    logger.info("Embedding 服务已就绪: %s", embedding_service.info())

    milvus_uri = os.getenv("MILVUS_URI", "http://milvus:19530")
    milvus_token = os.getenv("MILVUS_TOKEN", "")
    milvus_db = os.getenv("MILVUS_DB_NAME", "default")

    recognizer = IntentRecognizer(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
        embedding_service=embedding_service,
    )

    skills_dir = os.getenv("ECHOMIND_SKILLS_DIR", str(pathlib.Path(_ROOT) / "skills"))
    _skill_manager = SkillManager(
        root_dir=skills_dir,
        max_prompt_chars=int(os.getenv("ECHOMIND_SKILLS_MAX_PROMPT_CHARS", "5000")),
    )
    _skill_manager.load()

    _orchestrator = AgentOrchestrator(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
        skill_manager=_skill_manager,
        embedding_service=embedding_service,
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
    kb = KnowledgeBase(
        milvus_uri=milvus_uri,
        milvus_token=milvus_token,
        milvus_db=milvus_db,
        embedding_service=embedding_service,
    )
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
        _orchestrator.set_shared_tools(build_shared_rag_tools(_tool_manager))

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
        recognizer=recognizer,
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
        baseline_path=os.getenv("EVAL_BASELINE_PATH", "./data/eval/baseline.json"),
    )

    logger.info("知路教育辅导平台已就绪")
    yield

    await _monitor.stop()
    if _memory is not None:
        await _memory.close()
    logger.info("知路教育辅导平台已关闭")


# ── FastAPI ───────────────────────────────────────────────────────────────────
app = FastAPI(
    title="知路 Agent 教育辅导平台",
    description="面向在线教育场景的多 Agent 智能辅导系统（知识点答疑 / 作业辅导 / 学习计划 / 考试咨询 / 课程推荐）",
    version="3.0.0",
    lifespan=lifespan,
    docs_url="/docs",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── 请求/响应模型 ─────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message: str
    user_id: str = "student_01"
    conv_id: Optional[str] = None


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
    return {"status": "ok", "platform": "知路 Agent 教育辅导平台", "agents": _orchestrator.get_stats()}


@app.get("/skills", tags=["Skills"])
async def skills_summary():
    if _skill_manager is None:
        raise HTTPException(503, "Skills 未初始化")
    return _skill_manager.summary()


@app.post("/skills/reload", tags=["Skills"])
async def reload_skills():
    if _skill_manager is None:
        raise HTTPException(503, "Skills 未初始化")
    _skill_manager.reload()
    if _orchestrator is not None:
        _orchestrator.set_skill_manager(_skill_manager)
    return _skill_manager.summary()


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """
    教育辅导主对话接口：
      三层记忆读取 → 意图识别与教育实体提取 → 意图门控分层 RAG → 多 Agent 协同编排 → 写回记忆与学情画像
    """
    if _orchestrator is None or _memory is None:
        raise HTTPException(503, "服务未就绪")

    from agents.agent_orchestrator import Request as OrcReq
    from memory.conversation_memory import MsgRole

    conv_id = req.conv_id or str(uuid.uuid4())

    mem_ctx = await _memory.get_context(req.user_id, conv_id, query=req.message)
    history = [
        {"role": m.role.value, "content": m.content}
        for m in mem_ctx.recent_messages[-5:]
    ] if mem_ctx.recent_messages else None

    intent_result = await _orchestrator.recognize_intent(req.message, history=history)
    preferred_layer = _preferred_knowledge_layer(intent_result.intent)
    primary_subject = (intent_result.entities.get("subject") or [None])[0]
    kb_context, kb_used = await _build_knowledge_context(
        req.message,
        intent=intent_result.intent,
        layer=preferred_layer,
        subject=primary_subject,
    )
    full_context = "\n\n".join(part for part in (mem_ctx.to_prompt_text(), kb_context) if part)

    orch_req = OrcReq(
        message=req.message,
        user_id=req.user_id,
        conv_id=conv_id,
        context=full_context,
        history=history,
        entities=intent_result.entities,
        intent=intent_result.intent,
        intent_group=intent_result.intent_group,
        urgency=intent_result.urgency,
        intent_confidence=intent_result.confidence,
    )

    result = await _orchestrator.run(orch_req)

    await _memory.add_message(req.user_id, conv_id, MsgRole.USER, req.message)
    await _memory.add_message(req.user_id, conv_id, MsgRole.ASSISTANT, result.response)
    asyncio.create_task(_memory.update_profile(req.user_id, conv_id))

    return ChatResponse(
        conv_id=conv_id,
        request_id=result.request_id,
        response=result.response,
        intent=result.intent.value if result.intent else "other",
        intent_group=intent_result.intent_group,
        agent_type=result.agent_type.value,
        agent_types=[agent_type.value for agent_type in result.agent_types],
        primary_agent=result.primary_agent.value if result.primary_agent else result.agent_type.value,
        supporting_agents=[agent_type.value for agent_type in result.supporting_agents],
        tools_used=result.tools_used,
        routing_reason=result.routing_reason,
        routing_confidence=result.routing_confidence,
        escalated=result.escalated,
        latency_ms=round(result.latency_ms, 1),
        knowledge_used=kb_used or ("search_knowledge_base" in result.tools_used),
        knowledge_layer=preferred_layer if kb_used else None,
        entities=intent_result.entities,
        intent_confidence=round(intent_result.confidence, 4),
        intent_source_scores=intent_result.source_scores,
    )


async def _build_knowledge_context(
    message: str,
    intent=None,
    layer: Optional[str] = None,
    subject: Optional[str] = None,
    top_k: int = 3,
) -> tuple[str, bool]:
    """意图门控分层 RAG：复用查询改写、多路召回、LLM 重排与熔断降级。"""
    if _tool_manager is None:
        return "", False
    if not _should_use_knowledge(message, intent=intent):
        return "", False
    try:
        result = await _tool_manager.search_with_rewrite(
            "knowledge_search",
            message,
            top_k=top_k,
            layer=layer,
            subject=subject,
        )
        if not result.success or not isinstance(result.data, list) or not result.data:
            return "", False

        parts = [f"[分层知识库检索结果 | layer={layer or 'all'}]"]
        used = False
        for i, item in enumerate(result.data[:top_k], start=1):
            if not isinstance(item, dict):
                continue
            title = str(item.get("title", "未命名教材片段"))
            content = str(item.get("content", "")).strip()
            item_layer = str(item.get("layer", layer or "textbook"))
            score = item.get("score", "")
            if not content:
                continue
            used = True
            parts.append(f"{i}. [{item_layer}] 标题: {title}\n   相关度: {score}\n   内容: {content[:600]}")

        if not used:
            return "", False
        parts.append("请优先依据以上分层知识库内容进行教学解答；若知识库未覆盖细节，再结合严谨学科知识补充说明。")
        return "\n".join(parts), True
    except Exception as ex:
        logger.warning(f"构建分层知识库上下文失败: {ex}")
        return "", False


def _preferred_knowledge_layer(intent=None) -> Optional[str]:
    """按教育意图映射到优先检索的分层知识库。"""
    intent_value = getattr(intent, "value", intent)
    mapping = {
        "knowledge_qa":       "textbook",
        "concept_explain":    "textbook",
        "formula_derivation": "textbook",
        "homework_tutor":     "homework_bank",
        "problem_solving":    "homework_bank",
        "error_diagnosis":    "homework_bank",
        "study_plan":         "exam_guide",
        "schedule_planning":  "exam_guide",
        "weakness_review":    "homework_bank",
        "exam_consult":       "exam_guide",
        "exam_syllabus":      "exam_guide",
        "exam_strategy":      "exam_guide",
        "course_recommend":   "course_catalog",
        "course_matching":    "course_catalog",
        "learning_path":      "course_catalog",
    }
    return mapping.get(intent_value)


def _should_use_knowledge(message: str, intent=None) -> bool:
    """意图门控 RAG：跳过纯寒暄/致谢/人工转接，仅对有效教育请求触发知识库检索。"""
    msg = (message or "").strip().lower()
    if not msg:
        return False
    intent_value = getattr(intent, "value", intent)
    if intent_value in {"greeting", "feedback", "escalation", "human_handoff", "other"}:
        return False
    if intent_value in {
        "knowledge_qa", "concept_explain", "formula_derivation",
        "homework_tutor", "problem_solving", "error_diagnosis",
        "study_plan", "schedule_planning", "weakness_review",
        "exam_consult", "exam_syllabus", "exam_strategy",
        "course_recommend", "course_matching", "learning_path",
    }:
        return True
    greetings = {"你好", "您好", "嗨", "hi", "hello", "hey", "早上好", "晚上好", "老师好"}
    if msg in greetings:
        return False
    edu_keywords = [
        "知识点", "概念", "公式", "推导", "导数", "积分", "动态规划", "tcp", "虚拟内存",
        "作业", "这道题", "错题", "计划", "复习", "考纲", "考研", "高考", "六级", "408", "课程", "选课",
    ]
    return len(msg) >= 6 or any(kw in msg for kw in edu_keywords)


@app.get("/monitor")
async def monitor_summary():
    if _monitor is None:
        raise HTTPException(503, "服务未就绪")
    return _monitor.summary()


@app.get("/trace/tool/{request_id}", response_model=ToolTraceResponse)
async def get_tool_trace(request_id: str):
    if _orchestrator is None:
        raise HTTPException(503, "服务未就绪")
    trace = _orchestrator.get_tool_trace(request_id)
    return ToolTraceResponse(
        request_id=request_id,
        found=trace is not None,
        trace=trace or {},
    )


@app.get("/trace/tools", response_model=RecentToolTracesResponse)
async def list_recent_tool_traces(limit: int = 20):
    if _orchestrator is None:
        raise HTTPException(503, "服务未就绪")
    return RecentToolTracesResponse(items=_orchestrator.get_recent_tool_traces(limit=limit))


@app.get("/metrics")
async def prometheus_metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/search")
async def search(
    query: str,
    top_k: int = 5,
    layer: Optional[str] = None,
    subject: Optional[str] = None,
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


@app.post("/knowledge/add", tags=["知识库"])
async def add_knowledge(body: BatchDocInput):
    tool = _tool_manager._tools.get("knowledge_search") if _tool_manager else None
    if tool is None:
        raise HTTPException(503, "知识库未初始化")
    kb = tool.handler.__self__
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
):
    tool = _tool_manager._tools.get("knowledge_search") if _tool_manager else None
    if tool is None:
        raise HTTPException(503, "知识库未初始化")
    kb = tool.handler.__self__

    content = await file.read()
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(413, "文件大小超过 10MB 限制")

    text = content.decode("utf-8", errors="ignore")
    filename = file.filename or "unknown"

    if filename.endswith(".json"):
        import json as _json
        try:
            docs = _json.loads(text)
            if not isinstance(docs, list):
                raise HTTPException(400, "JSON 文件应为数组格式: [{title, content, layer?, subject?}, ...]")
            for doc in docs:
                if isinstance(doc, dict):
                    doc.setdefault("layer", layer)
                    doc.setdefault("subject", subject)
        except _json.JSONDecodeError as e:
            raise HTTPException(400, f"JSON 解析失败: {e}")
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
async def knowledge_stats():
    tool = _tool_manager._tools.get("knowledge_search") if _tool_manager else None
    if tool is None:
        raise HTTPException(503, "知识库未初始化")
    kb = tool.handler.__self__
    return {
        "total_chunks": await kb.doc_count_async(),
        "layers": await kb.layer_stats_async(),
        "backend": kb.backend_info(),
    }


@app.post("/eval/run")
async def run_eval(body: Optional[EvalRunInput] = None):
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

    if body and body.sample_size and body.sample_size > 0:
        n_dialog = max(1, min(len(dialog_cases), body.sample_size // 4 or 1))
        n_intent = max(1, min(len(intent_cases), body.sample_size - n_dialog))
        intent_cases = intent_cases[:n_intent]
        dialog_cases = dialog_cases[:n_dialog]

    report = await _evaluator.run(
        intent_cases=intent_cases,
        dialog_cases=dialog_cases,
    )
    return {
        "dataset_size":    len(DEFAULT_INTENT_CASES) + len(DEFAULT_DIALOG_CASES),
        "pass_rate":       report.pass_rate,
        "total":           report.total,
        "passed":          report.passed,
        "avg_scores":      report.avg_scores,
        "regressions":     report.regressions,
        "recommendations": report.recommendations,
        "results": [
            {
                "test_id":  r.test_id,
                "passed":   r.passed,
                "scores":   r.scores,
                "detail":   r.detail,
                "metadata": r.metadata,
            }
            for r in report.results
        ],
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

    user_id, conv_id = "cli_student", str(uuid.uuid4())

    while True:
        try:
            msg = input("学生: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n祝学习进步，再见！")
            break
        if not msg or msg.lower() in ("quit", "exit", "退出"):
            print("祝学习进步，再见！")
            break

        ctx = await mem.get_context(user_id, conv_id, query=msg)
        history = [
            {"role": m.role.value, "content": m.content}
            for m in ctx.recent_messages[-5:]
        ] if ctx.recent_messages else None
        req = Request(message=msg, user_id=user_id, conv_id=conv_id, context=ctx.to_prompt_text(), history=history)
        result = await orch.run(req)

        await mem.add_message(user_id, conv_id, MsgRole.USER, msg)
        await mem.add_message(user_id, conv_id, MsgRole.ASSISTANT, result.response)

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
