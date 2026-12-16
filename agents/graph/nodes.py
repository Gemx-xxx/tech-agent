"""
知路教育辅导平台 —— LangGraph 核心节点实现（局部替换编排层，复用全部既有 Service）

节点清单：
  - memory_read_node    复用 MemoryManager.get_context（Redis 工作记忆 + Milvus 情景记忆 + 学情画像）
  - intent_node         复用 IntentRecognizer.recognize（三路融合意图识别 + 结构化实体提取）
  - clarification_node  低置信度 OTHER 意图澄清节点
  - rag_node            复用意图门控分层 RAG（MCPToolManager.search_with_rewrite + 熔断/降级）
  - router_node         复用三层路由决策（意图映射 + 领域打分 + Monitor 性能降权 + 多 Agent 协作）
  - human_approval_node LangGraph interrupt() 人工教研/班主任审批节点（支持 Command(resume=...)）
  - 7 大专职 Agent 节点 general / knowledge_qa / homework_tutor / study_plan /
                        exam_consult / course_recommend / escalation
  - composer_node       复用 ResponseComposer 多 Agent 融合汇总
  - memory_write_node   复用 MemoryManager.add_message + 异步 update_profile
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

from langgraph.types import interrupt

from agents.graph.state import AgentDispatchInput, AgentExecutionPayload, ZhiLuGraphState
from core.intent_recognizer import IntentCategory, UrgencyLevel
from memory.conversation_memory import MsgRole

logger = logging.getLogger(__name__)


# ── 意图门控分层 RAG 辅助函数（从 api/main.py 沉淀至图节点，原入口保持兼容导出）──

def preferred_knowledge_layer(intent: Any = None) -> Optional[str]:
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


def should_use_knowledge(message: str, intent: Any = None) -> bool:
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


async def build_knowledge_context(
    tool_manager: Any,
    message: str,
    intent: Any = None,
    layer: Optional[str] = None,
    subject: Optional[str] = None,
    top_k: int = 3,
) -> Tuple[str, bool]:
    """意图门控分层 RAG：复用查询改写、多路召回、LLM 重排与熔断降级。"""
    if tool_manager is None:
        return "", False
    if not should_use_knowledge(message, intent=intent):
        return "", False
    try:
        try:
            result = await tool_manager.search_with_rewrite(
                "knowledge_search",
                message,
                top_k=top_k,
                layer=layer,
                subject=subject,
            )
        except TypeError:
            result = await tool_manager.search_with_rewrite(
                "knowledge_search",
                message,
                top_k=top_k,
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
        logger.warning("构建分层知识库上下文失败: %s", ex)
        return "", False


# ── State <-> Request 转换辅助 ────────────────────────────────────────────────

def parse_intent(intent_val: Optional[str]) -> Optional[IntentCategory]:
    if not intent_val:
        return None
    if isinstance(intent_val, IntentCategory):
        return intent_val
    try:
        return IntentCategory(intent_val)
    except ValueError:
        return IntentCategory.OTHER


def parse_urgency(urgency_val: Optional[str]) -> Optional[UrgencyLevel]:
    if not urgency_val:
        return None
    if isinstance(urgency_val, UrgencyLevel):
        return urgency_val
    try:
        return UrgencyLevel[str(urgency_val).upper()]
    except KeyError:
        return None


def state_to_request(state: Dict[str, Any], request_cls: type) -> Any:
    """将 LangGraph 状态或 Send 派发字典还原为编排器 Request 对象。"""
    full_ctx = state.get("full_context") or state.get("context") or ""
    return request_cls(
        message=state.get("message", ""),
        user_id=state.get("user_id", "student_01"),
        conv_id=state.get("conv_id", ""),
        context=full_ctx,
        history=state.get("history") or None,
        entities=dict(state.get("entities") or {}),
        intent=parse_intent(state.get("intent")),
        intent_group=state.get("intent_group"),
        urgency=parse_urgency(state.get("urgency")),
        intent_confidence=float(state.get("intent_confidence", 1.0)),
        request_id=state.get("request_id", ""),
        require_human_approval=bool(state.get("require_human_approval", False)),
    )


def _merge_context_parts(*parts: Optional[str]) -> str:
    seen: List[str] = []
    for p in parts:
        cleaned = (p or "").strip()
        if cleaned and cleaned not in seen:
            seen.append(cleaned)
    return "\n\n".join(seen)


# ── 节点工厂：绑定现有核心 Service ────────────────────────────────────────────

def make_memory_read_node(
    get_memory_manager: Callable[[], Optional[Any]],
) -> Callable[[ZhiLuGraphState], Any]:
    """图入口读记忆节点：复用 MemoryManager.get_context。"""

    async def memory_read_node(state: ZhiLuGraphState) -> Dict[str, Any]:
        memory = get_memory_manager()
        base_context = state.get("context", "") or ""
        if memory is None or state.get("skip_memory_read"):
            return {
                "full_context": _merge_context_parts(base_context, state.get("memory_context"), state.get("rag_context")),
                "graph_trace": ["memory_read(skipped)"],
            }

        try:
            mem_ctx = await memory.get_context(
                state["user_id"],
                state["conv_id"],
                query=state.get("message", ""),
            )
            mem_text = mem_ctx.to_prompt_text()
            history = state.get("history")
            if not history and mem_ctx.recent_messages:
                history = [
                    {"role": m.role.value, "content": m.content}
                    for m in mem_ctx.recent_messages[-5:]
                ]
            return {
                "memory_context": mem_text,
                "history": history or [],
                "full_context": _merge_context_parts(mem_text, base_context),
                "graph_trace": ["memory_read"],
            }
        except Exception as ex:
            logger.warning("memory_read 节点失败，继续执行主流程: %s", ex)
            return {
                "full_context": base_context,
                "graph_trace": ["memory_read(error_fallback)"],
            }

    return memory_read_node


def make_intent_node(
    orchestrator: Any,
    request_cls: type,
) -> Callable[[ZhiLuGraphState], Any]:
    """意图识别节点：复用 IntentRecognizer 三路融合 + 教育实体提取。"""

    async def intent_node(state: ZhiLuGraphState) -> Dict[str, Any]:
        intent_val = state.get("intent")
        intent_group = state.get("intent_group")
        urgency_val = state.get("urgency")
        intent_confidence = float(state.get("intent_confidence", 1.0))
        source_scores = dict(state.get("intent_source_scores") or {})
        entities = dict(state.get("entities") or {})

        if not intent_val:
            intent_result = await orchestrator.recognize_intent(
                state.get("message", ""),
                history=state.get("history") or None,
            )
            intent_val = intent_result.intent.value
            intent_group = intent_result.intent_group
            urgency_val = intent_result.urgency.name
            intent_confidence = float(intent_result.confidence)
            source_scores = dict(intent_result.source_scores or {})
            if not entities:
                entities = dict(intent_result.entities or {})

        probe_req = state_to_request(
            {
                **state,
                "intent": intent_val,
                "intent_group": intent_group,
                "urgency": urgency_val,
                "intent_confidence": intent_confidence,
                "entities": entities,
            },
            request_cls,
        )
        needs_clarification = bool(orchestrator._needs_clarification(probe_req))

        return {
            "intent": intent_val,
            "intent_group": intent_group or "other",
            "urgency": urgency_val,
            "intent_confidence": intent_confidence,
            "intent_source_scores": source_scores,
            "entities": entities,
            "needs_clarification": needs_clarification,
            "graph_trace": ["intent"],
        }

    return intent_node


def make_clarification_node() -> Callable[[ZhiLuGraphState], Any]:
    """低置信度 OTHER 意图澄清节点。"""

    async def clarification_node(state: ZhiLuGraphState) -> Dict[str, Any]:
        return {
            "primary_agent": "general",
            "supporting_agents": [],
            "active_agent_types": ["general"],
            "routing_reason": "低置信度 OTHER 意图，先引导澄清学习诉求",
            "routing_confidence": float(state.get("intent_confidence", 0.0)),
            "escalated": False,
            "tools_used": [],
            "tool_traces": [],
            "final_response": (
                "我还不能完全确定你当前最需要哪方面的学习帮助。"
                "可以告诉我你需要「知识点答疑」「作业题辅导」「学习计划制定」「考试大纲咨询」还是「课程推荐」吗？"
                "如果能补充一下学科或当前年级/目标考试，我会帮你更精准地解答。"
            ),
            "graph_trace": ["clarification"],
        }

    return clarification_node


def make_rag_node(
    get_rag_tool_manager: Callable[[], Optional[Any]],
) -> Callable[[ZhiLuGraphState], Any]:
    """意图门控分层 RAG 节点：复用 MCPToolManager + Milvus 2.5 混合检索与熔断降级。"""

    async def rag_node(state: ZhiLuGraphState) -> Dict[str, Any]:
        tool_manager = get_rag_tool_manager()
        base_full = _merge_context_parts(state.get("memory_context"), state.get("context"))

        if tool_manager is None or state.get("skip_rag"):
            return {
                "full_context": base_full,
                "knowledge_used": bool(state.get("knowledge_used", False)),
                "knowledge_layer": state.get("knowledge_layer"),
                "graph_trace": ["rag(skipped)"],
            }

        intent_obj = parse_intent(state.get("intent"))
        layer = preferred_knowledge_layer(intent_obj)
        entities = state.get("entities") or {}
        primary_subject = (entities.get("subject") or [None])[0]

        kb_context, kb_used = await build_knowledge_context(
            tool_manager=tool_manager,
            message=state.get("message", ""),
            intent=intent_obj,
            layer=layer,
            subject=primary_subject,
        )
        return {
            "rag_context": kb_context,
            "full_context": _merge_context_parts(base_full, kb_context),
            "knowledge_used": kb_used,
            "knowledge_layer": layer if kb_used else None,
            "graph_trace": [f"rag({layer or 'all'})" if kb_used else "rag(gated_off)"],
        }

    return rag_node


def make_router_node(
    orchestrator: Any,
    request_cls: type,
) -> Callable[[ZhiLuGraphState], Any]:
    """三层路由节点：意图映射 + 领域打分 + Monitor 性能降权 + 复合协作检测。"""

    async def router_node(state: ZhiLuGraphState) -> Dict[str, Any]:
        req = state_to_request(state, request_cls)
        decision = orchestrator._route_decision(req)
        return {
            "primary_agent": decision.primary_agent.value,
            "supporting_agents": [a.value for a in decision.supporting_agents],
            "routing_reason": decision.reason,
            "routing_confidence": decision.confidence,
            "graph_trace": [f"router({decision.primary_agent.value})"],
        }

    return router_node


def make_human_approval_node(valid_agent_values: set[str]) -> Callable[[ZhiLuGraphState], Any]:
    """
    LangGraph 原生 interrupt() 人工审批节点：
      - 当检测到人工升级/教务高优场景且开启 require_human_approval 时暂停图执行并持久化检查点
      - 教研/班主任通过 Command(resume={"approved": True/False, "note": ..., "redirect_agent": ...}) 恢复
    """

    async def human_approval_node(state: ZhiLuGraphState) -> Dict[str, Any]:
        payload = {
            "type": "human_approval",
            "request_id": state.get("request_id", ""),
            "user_id": state.get("user_id", ""),
            "conv_id": state.get("conv_id", ""),
            "thread_id": state.get("thread_id", ""),
            "message": state.get("message", ""),
            "intent": state.get("intent"),
            "urgency": state.get("urgency"),
            "entities": state.get("entities") or {},
            "proposed_agent": state.get("primary_agent") or "escalation",
            "prompt": "检测到人工教研/班主任升级请求，请审批确认是否转接人工，或重定向给其他专职辅导 Agent。",
        }
        decision = interrupt(payload)

        approved = True
        note = ""
        redirect_agent = "escalation"
        normalized_decision: Dict[str, Any] = {}

        if isinstance(decision, bool):
            approved = decision
            normalized_decision = {"approved": approved}
            redirect_agent = "escalation" if approved else "general"
        elif isinstance(decision, dict):
            approved = bool(decision.get("approved", True))
            note = str(decision.get("note", "") or "").strip()
            candidate = str(decision.get("redirect_agent", "") or "").strip().lower()
            if approved:
                redirect_agent = "escalation"
            elif candidate in valid_agent_values:
                redirect_agent = candidate
            else:
                redirect_agent = "general"
            normalized_decision = {
                "approved": approved,
                "note": note,
                "redirect_agent": redirect_agent,
            }
        else:
            note = str(decision or "").strip()
            normalized_decision = {"approved": True, "note": note, "redirect_agent": "escalation"}

        return {
            "human_approval_decision": normalized_decision,
            "approval_redirect_agent": redirect_agent,
            "approval_note": note,
            "primary_agent": redirect_agent,
            "supporting_agents": [],
            "graph_trace": [f"human_approval({'approved' if approved else f'redirect:{redirect_agent}'})"],
        }

    return human_approval_node


def make_specialist_agent_node(
    orchestrator: Any,
    agent_type: Any,
    request_cls: type,
) -> Callable[[AgentDispatchInput], Any]:
    """为 7 大专职教育 Agent 各自生成独立命名节点（支持单节点执行与 Send 并行扇出）。"""

    async def specialist_node(dispatch: AgentDispatchInput) -> Dict[str, Any]:
        req = state_to_request(dispatch, request_cls)
        response = await orchestrator._execute(req, agent_type)

        content = response.content
        approval_note = (dispatch.get("approval_note") or "").strip()
        if approval_note and agent_type.value == "escalation":
            content = f"{content}\n\n[教研/班主任审批备注]：{approval_note}"

        payload: AgentExecutionPayload = {
            "agent_type": response.agent_type.value,
            "content": content,
            "success": response.success,
            "confidence": response.confidence,
            "latency_ms": response.latency_ms,
            "escalate": response.escalate,
            "tools_used": list(response.tools_used),
            "tool_traces": list(response.tool_traces),
            "is_primary": bool(dispatch.get("is_primary", True)),
        }
        return {
            "agent_responses": [payload],
            "graph_trace": [f"agent:{agent_type.value}"],
        }

    return specialist_node


def make_composer_node(
    orchestrator: Any,
    agent_type_enum: type,
    agent_response_cls: type,
    request_cls: type,
) -> Callable[[ZhiLuGraphState], Any]:
    """多 Agent 汇总节点：按主次教学逻辑排序并复用 ResponseComposer 融合回复。"""

    async def composer_node(state: ZhiLuGraphState) -> Dict[str, Any]:
        req = state_to_request(state, request_cls)
        raw_responses = list(state.get("agent_responses") or [])

        primary_val = state.get("primary_agent") or "general"
        support_order = list(state.get("supporting_agents") or [])

        def _sort_key(item: AgentExecutionPayload) -> Tuple[int, int]:
            if item.get("is_primary") or item.get("agent_type") == primary_val:
                return (0, 0)
            at = item.get("agent_type", "")
            idx = support_order.index(at) if at in support_order else 999
            return (1, idx)

        ordered = sorted(raw_responses, key=_sort_key)
        responses = [
            agent_response_cls(
                agent_type=agent_type_enum(item.get("agent_type", "general")),
                content=item.get("content", ""),
                success=bool(item.get("success", False)),
                confidence=float(item.get("confidence", 1.0)),
                latency_ms=float(item.get("latency_ms", 0.0)),
                escalate=bool(item.get("escalate", False)),
                tools_used=list(item.get("tools_used") or []),
                tool_traces=list(item.get("tool_traces") or []),
            )
            for item in ordered
        ]

        if not responses:
            final_text = "抱歉，当前所有辅导模块均处理失败，请稍后重试。"
        elif len(responses) == 1:
            final_text = responses[0].content
        else:
            final_text = await orchestrator._composer.compose(req, responses)

        intent_obj = parse_intent(state.get("intent"))
        urgency_obj = parse_urgency(state.get("urgency"))
        approval_decision = state.get("human_approval_decision")

        # 若人工审批明确驳回并重定向给其他辅导 Agent，则不强制标记为 escalated
        rejected_redirect = (
            isinstance(approval_decision, dict)
            and approval_decision.get("approved") is False
            and (state.get("approval_redirect_agent") or "") != "escalation"
        )

        escalated = any(r.escalate for r in responses)
        if not rejected_redirect and (
            urgency_obj == UrgencyLevel.CRITICAL
            or intent_obj in (IntentCategory.ESCALATION, IntentCategory.HUMAN_HANDOFF)
        ):
            escalated = True

        tools_used = list(
            dict.fromkeys(
                tool_name
                for r in responses
                for tool_name in r.tools_used
            )
        )
        tool_traces = [
            trace
            for r in responses
            for trace in r.tool_traces
        ]
        active_agents = [r.agent_type.value for r in responses if r.success] or [
            r.agent_type.value for r in responses
        ] or [primary_val]

        return {
            "final_response": final_text,
            "escalated": escalated,
            "active_agent_types": active_agents,
            "tools_used": tools_used,
            "tool_traces": tool_traces,
            "knowledge_used": bool(state.get("knowledge_used")) or ("search_knowledge_base" in tools_used),
            "graph_trace": ["composer"],
        }

    return composer_node


def make_memory_write_node(
    get_memory_manager: Callable[[], Optional[Any]],
) -> Callable[[ZhiLuGraphState], Any]:
    """图出口写记忆节点：复用 MemoryManager.add_message 与异步 update_profile。"""

    async def memory_write_node(state: ZhiLuGraphState) -> Dict[str, Any]:
        memory = get_memory_manager()
        if memory is None or state.get("skip_memory_write"):
            return {"graph_trace": ["memory_write(skipped)"]}

        try:
            user_id = state["user_id"]
            conv_id = state["conv_id"]
            await memory.add_message(user_id, conv_id, MsgRole.USER, state.get("message", ""))
            await memory.add_message(user_id, conv_id, MsgRole.ASSISTANT, state.get("final_response", ""))
            asyncio.create_task(memory.update_profile(user_id, conv_id))
            return {"graph_trace": ["memory_write"]}
        except Exception as ex:
            logger.warning("memory_write 节点失败，忽略不影响回复: %s", ex)
            return {"graph_trace": ["memory_write(error_fallback)"]}

    return memory_write_node
