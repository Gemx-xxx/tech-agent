"""
知路教育辅导平台 —— LangGraph 核心节点实现（含 Reflexion 反思闭环与 CORRECTION 纠偏）

节点清单：
  - input_guard_node         前置输入安全守卫：拦截 Prompt Injection / System Prompt 窃取 / 考场作弊，命中即短路 END 防记忆污染
  - memory_read_node         复用 MemoryManager.get_context
  - intent_node              复用 IntentRecognizer.recognize（含 CORRECTION 纠偏意图）
  - correction_diagnose_node 处理 CORRECTION 意图：异步记录 P0 Bad Case，区分歧义澄清与可行动纠偏
  - clarification_node       低置信度 OTHER 或歧义纠偏的引导澄清节点
  - rag_node                 意图门控分层 RAG（支持 Reflexion 重试时自动放宽 layer/subject 跨层兜底）
  - router_node              三层路由决策（支持排除错误 Agent 与纠偏主题融合）
  - human_approval_node      LangGraph interrupt() 人工审批节点
  - task_decompose_node      按需复合任务拆解：单任务 0ms 跳过，多 Agent 复合诉求由轻量 LLM 拆成专属 sub_query + depends_on
  - reflection_recall_node   Reflexion 答前召回：从 Milvus 反思经验库检索高相似度历史教训并注入负约束
  - 7 大专职 Agent 节点      general / knowledge_qa / homework_tutor / study_plan /
                             exam_consult / course_recommend / escalation
  - wave_gate_node           DAG 依赖波次汇合门控：Wave 1 并行完成后若存在依赖子任务则注入前置专家结论派发 Wave 2，否则进 composer
  - composer_node            复用 ResponseComposer 多 Agent 融合汇总
  - quality_gate_node        两级漏斗偏差检查：第一级硬性指标（0 Token）+ 第二级按需轻量 LLM 二元 Checklist
  - reflect_node             Reflexion 反思节点：生成当场修改指令 + 跨轮泛化教训并回流重试（限次 <= 1）
  - memory_write_node        写回记忆 + 仅将“重试验证通过”的教训写入 ReflectionMemory + 记录 P0/P1 Bad Case
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from langchain_core.messages import HumanMessage
from langgraph.types import interrupt

from agents.graph.state import AgentDispatchInput, AgentExecutionPayload, ZhiLuGraphState
from core.input_guard import InputGuard
from core.intent_recognizer import IntentCategory, UrgencyLevel
from core.langchain_llm import extract_langchain_text
from core.task_decomposer import TaskDecomposer, build_fallback_subtasks, partition_wave_tasks
from memory.conversation_memory import MsgRole

logger = logging.getLogger(__name__)


# ── 后台任务安全托管（避免裸 asyncio.create_task 静默吞异常）──────────────────

_BACKGROUND_TASKS: set[asyncio.Task[Any]] = set()


def _spawn_background(coro: Any, label: str) -> None:
    try:
        task = asyncio.create_task(coro)
    except RuntimeError:
        return
    _BACKGROUND_TASKS.add(task)

    def _done(t: asyncio.Task[Any]) -> None:
        _BACKGROUND_TASKS.discard(t)
        if not t.cancelled():
            exc = t.exception()
            if exc is not None:
                logger.warning("后台异步任务 %s 失败: %s", label, exc)

    task.add_done_callback(_done)


async def drain_background_tasks(timeout: float = 5.0) -> None:
    """在服务优雅关闭前排空所有托管中的后台任务（画像更新/Bad Case 落盘），防止关闭 Redis 后报错。"""
    pending = [t for t in list(_BACKGROUND_TASKS) if not t.done()]
    if not pending:
        return
    try:
        await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), timeout=timeout)
    except asyncio.TimeoutError:
        logger.warning("关闭时仍有 %d 个后台任务未在 %.1fs 内完成", len(pending), timeout)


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


async def build_knowledge_context_with_meta(
    tool_manager: Any,
    message: str,
    intent: Any = None,
    layer: Optional[str] = None,
    subject: Optional[str] = None,
    top_k: int = 3,
    force_search: bool = False,
) -> Tuple[str, bool, float, bool]:
    """
    意图门控分层 RAG（返回 context_text, knowledge_used, top_score, fallback_used）。
    """
    if tool_manager is None:
        return "", False, 0.0, False
    if not force_search and not should_use_knowledge(message, intent=intent):
        return "", False, 0.0, False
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
            return "", False, 0.0, False

        parts = [f"[分层知识库检索结果 | layer={layer or 'all'}]"]
        used = False
        top_score = 0.0
        fallback_used = False
        for i, item in enumerate(result.data[:top_k], start=1):
            if not isinstance(item, dict):
                continue
            if item.get("fallback"):
                fallback_used = True
            title = str(item.get("title", "未命名教材片段"))
            content = str(item.get("content", "")).strip()
            item_layer = str(item.get("layer", layer or "textbook"))
            score = item.get("score", "")
            try:
                score_f = float(score)
                if score_f > top_score:
                    top_score = score_f
            except (TypeError, ValueError):
                pass
            if not content:
                continue
            used = True
            parts.append(f"{i}. [{item_layer}] 标题: {title}\n   相关度: {score}\n   内容: {content[:600]}")

        if not used:
            return "", False, 0.0, fallback_used
        parts.append("请优先依据以上分层知识库内容进行教学解答；若知识库未覆盖细节，再结合严谨学科知识补充说明。")
        return "\n".join(parts), True, round(top_score, 4), fallback_used
    except Exception as ex:
        logger.warning("构建分层知识库上下文失败: %s", ex)
        return "", False, 0.0, False


async def build_knowledge_context(
    tool_manager: Any,
    message: str,
    intent: Any = None,
    layer: Optional[str] = None,
    subject: Optional[str] = None,
    top_k: int = 3,
) -> Tuple[str, bool]:
    """意图门控分层 RAG（保持原有二元组返回签名兼容）。"""
    ctx, used, _, _ = await build_knowledge_context_with_meta(
        tool_manager=tool_manager,
        message=message,
        intent=intent,
        layer=layer,
        subject=subject,
        top_k=top_k,
    )
    return ctx, used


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
    msg = state.get("effective_message") or state.get("message", "")
    return request_cls(
        message=msg,
        user_id=state.get("user_id", "student_01"),
        conv_id=state.get("conv_id", ""),
        context=full_ctx,
        task_state=dict(state.get("task_state") or {}),
        task_state_text=str(state.get("task_state_text") or ""),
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


def _extract_last_turn_pair(history: List[Dict[str, str]]) -> Tuple[str, str]:
    """从对话历史中提取最近一轮的 (学生提问, AI 回复)。"""
    last_user = ""
    last_assistant = ""
    for msg in reversed(history or []):
        role = str(msg.get("role", "")).lower()
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        if role == "assistant" and not last_assistant:
            last_assistant = content
        elif role == "user" and not last_user:
            last_user = content
        if last_user and last_assistant:
            break
    return last_user, last_assistant


# ── 节点工厂：绑定现有核心 Service ────────────────────────────────────────────

def make_input_guard_node(
    orchestrator: Any,
) -> Callable[[ZhiLuGraphState], Any]:
    """
    入口前置安全守卫节点：
      - 位于 START -> input_guard -> (END | memory_read) 最前端；
      - 拦截 Prompt Injection / 越狱指令 / System Prompt 窃取 / 考场实时作弊；
      - 命中时直接返回固定合规拒答话术并短路至 END，跳过 Agent、工具调用与 memory_write（防止恶意指令污染长期记忆）。
    """

    async def input_guard_node(state: ZhiLuGraphState) -> Dict[str, Any]:
        if not state.get("enable_input_guard", True):
            return {
                "security_blocked": False,
                "security_block_category": "",
                "security_block_reason": "",
                "graph_trace": ["input_guard(disabled)"],
            }

        guard = getattr(orchestrator, "_input_guard", None)
        if guard is None:
            guard = InputGuard(enabled=True, llm_guard_enabled=False)

        guard_chat_model = getattr(orchestrator, "_guard_chat_model", None) or getattr(
            orchestrator, "_critic_chat_model", None
        )
        decision = await guard.check(
            state.get("message", ""),
            chat_model=guard_chat_model,
        )
        if not decision.blocked:
            return {
                "security_blocked": False,
                "security_block_category": "",
                "security_block_reason": "",
                "graph_trace": ["input_guard(pass)"],
            }

        logger.warning(
            "前置安全守卫拦截请求: user=%s category=%s rule=%s source=%s",
            state.get("user_id", ""),
            decision.category,
            decision.matched_rule,
            decision.source,
        )
        return {
            "security_blocked": True,
            "security_block_category": decision.category,
            "security_block_reason": decision.reason,
            "skip_memory_write": True,
            "intent": "other",
            "intent_group": "security_blocked",
            "intent_confidence": 1.0,
            "primary_agent": "general",
            "supporting_agents": [],
            "active_agent_types": ["general"],
            "routing_reason": f"input_guard_blocked:{decision.category}:{decision.reason}",
            "routing_confidence": 1.0,
            "quality_passed": True,
            "escalated": False,
            "tools_used": [],
            "tool_traces": [],
            "final_response": decision.safe_reply,
            "graph_trace": [f"input_guard(blocked:{decision.category})"],
        }

    return input_guard_node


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
            task_state_dict = dict(getattr(mem_ctx, "task_state", None) or {})
            task_state_text = (
                mem_ctx.to_task_state_text()
                if hasattr(mem_ctx, "to_task_state_text")
                else ""
            )
            history = state.get("history")
            if not history and mem_ctx.recent_messages:
                history = [
                    {"role": m.role.value, "content": m.content}
                    for m in mem_ctx.recent_messages[-5:]
                ]
            trace_label = (
                "memory_read(task_state)"
                if task_state_text
                else "memory_read"
            )
            return {
                "memory_context": mem_text,
                "task_state": task_state_dict,
                "task_state_text": task_state_text,
                "history": history or [],
                "full_context": _merge_context_parts(mem_text, base_context),
                "graph_trace": [trace_label],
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


def make_correction_diagnose_node(
    get_bad_case_store: Callable[[], Optional[Any]],
) -> Callable[[ZhiLuGraphState], Any]:
    """
    CORRECTION 纠偏归因节点：
      1. 异步将上一轮被否定的案发现场记录为 P0 Bad Case；
      2. 判断本轮纠偏是否包含明确新方向/风格要求：
         - 仅吐槽“答非所问/没答到点上” → 走 clarification 给 3 个精准方向选项；
         - 含新学科/场景/讲法诉求 → 注入负约束 + 放宽 RAG，重新进入 rag → router。
    """
    actionable_cues = [
        "计划", "复习", "时间表", "规划", "考纲", "分值", "考点", "备考", "冲刺",
        "课程", "选课", "网课", "路线", "作业", "这道题", "错题", "错因", "推导",
        "公式", "概念", "几何意义", "物理意义", "例子", "类比", "通俗", "简短", "直接",
        "步骤", "详细", "举例", "对比", "区别",
    ]
    style_cues = ["通俗", "例子", "类比", "举例", "简短", "直接", "详细", "换种讲法", "换个讲法", "太抽象", "讲太快"]

    async def correction_diagnose_node(state: ZhiLuGraphState) -> Dict[str, Any]:
        message = (state.get("message") or "").strip()
        history = list(state.get("history") or [])
        entities = dict(state.get("entities") or {})
        last_user, last_assistant = _extract_last_turn_pair(history)

        store = get_bad_case_store()
        if store is not None:
            _spawn_background(
                store.record_case_async(
                    priority="P0",
                    trigger_source="user_correction",
                    failure_reason="user_reported_off_topic",
                    user_id=state.get("user_id", "student_01"),
                    conv_id=state.get("conv_id", ""),
                    request_id=state.get("request_id", ""),
                    message=last_user or message,
                    intent=state.get("intent"),
                    primary_agent=state.get("primary_agent"),
                    first_draft_response=last_assistant,
                    fix_instruction=message,
                    graph_trace=list(state.get("graph_trace") or []) + ["correction_diagnose"],
                ),
                label="record_correction_bad_case",
            )

        has_entities = any(bool(v) for v in entities.values())
        has_actionable_cue = any(cue in message for cue in actionable_cues)
        has_style_cue = any(cue in message for cue in style_cues)

        if not has_entities and not has_actionable_cue:
            anchor = f"（针对你刚才提到的「{last_user[:40]}」）" if last_user else ""
            clarify_msg = (
                f"抱歉，我刚才的回答没有准确命中你的核心需求{anchor}。\n"
                "为了这一次直接帮到你，可以回复序号或补充一句你最想要的方向吗？\n"
                "1. 换一种更通俗直观的例子/类比重新讲解核心概念\n"
                "2. 聚焦某一道具体题目或公式推导步骤进行分步引导\n"
                "3. 切换为制定学习复习计划、考试大纲解析或课程推荐"
            )
            return {
                "is_correction_turn": True,
                "needs_clarification": True,
                "clarification_message": clarify_msg,
                "quality_trigger_source": "user_correction",
                "quality_failure_reason": "ambiguous_correction",
                "graph_trace": ["correction_diagnose(ambiguous)"],
            }

        # 可行动纠偏：构造负约束，并融合上一轮主题词（防止学生只说“用通俗例子再讲一遍”丢失原知识点）
        neg_constraints = list(state.get("negative_constraints") or [])
        if last_assistant:
            neg_constraints.append(
                f"上一轮回复（摘要：{last_assistant[:140]}）被学生反馈未答到点子上，禁止复述原讲解套路，必须紧扣学生本轮新要求重写。"
            )
        else:
            neg_constraints.append("学生明确反馈上一轮回答跑题，必须紧扣本轮诉求正面直答。")

        if has_style_cue:
            neg_constraints.append("请切换为更通俗直观的表达方式，先给核心结论或生活类比，再给具体示例。")

        effective_msg = message
        if last_user and not has_entities:
            effective_msg = f"上一轮问题：{last_user}\n学生本轮纠偏要求：{message}"

        # 交由 router 按本轮具体词/实体重算最合适专职 Agent，不再被 correction 固定锁死
        return {
            "is_correction_turn": True,
            "needs_clarification": False,
            "effective_message": effective_msg,
            "intent": None,
            "intent_group": "correction",
            "rag_relaxed": True,
            "negative_constraints": neg_constraints,
            "reflection_note": f"学生显式纠偏：{message}",
            "generalized_lesson": (
                f"当学生对「{last_user[:40] or message[:40]}」反馈回答偏题或过于抽象时，"
                "需先直击核心定义与通俗例子，避免偏离学生真实目标。"
            ),
            "quality_trigger_source": "user_correction",
            "quality_failure_reason": "style_mismatch" if has_style_cue else "off_topic",
            "graph_trace": ["correction_diagnose(actionable)"],
        }

    return correction_diagnose_node


def make_clarification_node() -> Callable[[ZhiLuGraphState], Any]:
    """低置信度 OTHER 或歧义纠偏的引导澄清节点。"""

    async def clarification_node(state: ZhiLuGraphState) -> Dict[str, Any]:
        custom_msg = (state.get("clarification_message") or "").strip()
        default_msg = (
            "我还不能完全确定你当前最需要哪方面的学习帮助。"
            "可以告诉我你需要「知识点答疑」「作业题辅导」「学习计划制定」「考试大纲咨询」还是「课程推荐」吗？"
            "如果能补充一下学科或当前年级/目标考试，我会帮你更精准地解答。"
        )
        reason = (
            "学生反馈上一轮答非所问且未说明新方向，提供候选方向快速澄清"
            if state.get("is_correction_turn")
            else "低置信度 OTHER 意图，先引导澄清学习诉求"
        )
        return {
            "primary_agent": "general",
            "supporting_agents": [],
            "active_agent_types": ["general"],
            "routing_reason": reason,
            "routing_confidence": float(state.get("intent_confidence", 0.0)),
            "escalated": False,
            "quality_passed": True,
            "tools_used": [],
            "tool_traces": [],
            "final_response": custom_msg or default_msg,
            "graph_trace": ["clarification"],
        }

    return clarification_node


def make_rag_node(
    get_rag_tool_manager: Callable[[], Optional[Any]],
) -> Callable[[ZhiLuGraphState], Any]:
    """意图门控分层 RAG 节点：支持 Reflexion 重试时自动放宽 layer/subject 做跨层兜底检索。"""

    async def rag_node(state: ZhiLuGraphState) -> Dict[str, Any]:
        tool_manager = get_rag_tool_manager()
        base_full = _merge_context_parts(state.get("memory_context"), state.get("context"))

        if tool_manager is None or state.get("skip_rag"):
            return {
                "full_context": base_full,
                "knowledge_used": bool(state.get("knowledge_used", False)),
                "knowledge_layer": state.get("knowledge_layer"),
                "rag_attempted": False,
                "graph_trace": ["rag(skipped)"],
            }

        relaxed = bool(state.get("rag_relaxed", False))
        intent_obj = parse_intent(state.get("intent"))
        query_msg = state.get("effective_message") or state.get("message", "")
        layer = None if relaxed else preferred_knowledge_layer(intent_obj)
        entities = state.get("entities") or {}
        primary_subject = None if relaxed else (entities.get("subject") or [None])[0]

        attempted = relaxed or should_use_knowledge(query_msg, intent=intent_obj)
        kb_context, kb_used, top_score, fallback_used = await build_knowledge_context_with_meta(
            tool_manager=tool_manager,
            message=query_msg,
            intent=intent_obj,
            layer=layer,
            subject=primary_subject,
            force_search=relaxed,
        )
        label = (
            "rag(relaxed_all)"
            if relaxed and kb_used
            else f"rag({layer or 'all'})"
            if kb_used
            else "rag(relaxed_empty)"
            if relaxed
            else "rag(gated_off)"
        )
        return {
            "rag_context": kb_context,
            "full_context": _merge_context_parts(base_full, kb_context),
            "knowledge_used": kb_used,
            "knowledge_layer": (layer or "all") if kb_used else None,
            "rag_attempted": attempted,
            "rag_top_score": top_score,
            "rag_fallback_used": fallback_used,
            "graph_trace": [label],
        }

    return rag_node


def make_router_node(
    orchestrator: Any,
    request_cls: type,
) -> Callable[[ZhiLuGraphState], Any]:
    """三层路由节点：意图映射 + 领域打分 + Monitor 性能降权 + 复合协作检测。"""

    async def router_node(state: ZhiLuGraphState) -> Dict[str, Any]:
        # 若人工审批已作出重定向决策，Reflexion 重试时必须沿用审核结果，防止被重算回 escalation 触发二次挂起
        prior_decision = state.get("human_approval_decision")
        prior_redirect = state.get("approval_redirect_agent")
        if prior_decision and prior_redirect:
            return {
                "primary_agent": str(prior_redirect),
                "supporting_agents": [],
                "routing_reason": f"沿用人工审批决策（redirect={prior_redirect}）",
                "routing_confidence": 1.0,
                "graph_trace": [f"router({prior_redirect}:approval_locked)"],
            }

        req = state_to_request(state, request_cls)
        decision = orchestrator._route_decision(req)

        primary = decision.primary_agent.value
        supporting = [a.value for a in decision.supporting_agents]
        excluded = set(state.get("excluded_agents") or [])
        if primary in excluded and supporting:
            primary = supporting.pop(0)

        return {
            "primary_agent": primary,
            "supporting_agents": supporting,
            "routing_reason": decision.reason,
            "routing_confidence": decision.confidence,
            "graph_trace": [f"router({primary})"],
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


def make_task_decompose_node(
    orchestrator: Any,
) -> Callable[[ZhiLuGraphState], Any]:
    """
    按需复合任务拆解节点（位于 router / human_approval 之后、reflection_recall 之前）：
      - 单 Agent 请求：0ms 直接跳过，包装单条 subtask 透传；
      - 多 Agent 复合请求：调用轻量 LLM 拆解为各专职 Agent 专属 sub_query + depends_on 依赖图；
      - 任何异常或未配置模型自动降级回原句并行广播，确保零报错。
    """

    async def task_decompose_node(state: ZhiLuGraphState) -> Dict[str, Any]:
        primary = state.get("primary_agent") or "general"
        supporting = list(state.get("supporting_agents") or [])
        effective_msg = (state.get("effective_message") or state.get("message", "")).strip()

        if not state.get("enable_task_decompose", True):
            subtasks = build_fallback_subtasks(
                message=effective_msg,
                primary_agent=primary,
                supporting_agents=supporting,
            )
            return {
                "subtasks": subtasks,
                "task_decompose_mode": "disabled",
                "pending_wave_tasks": [],
                "wave_round": 1,
                "graph_trace": ["task_decompose(disabled)"],
            }

        decomposer = getattr(orchestrator, "_task_decomposer", None)
        if decomposer is None:
            decomposer = TaskDecomposer(enabled=True)

        decomposer_model = getattr(orchestrator, "_decomposer_chat_model", None) or getattr(
            orchestrator, "_critic_chat_model", None
        )
        subtasks, mode = await decomposer.decompose(
            message=effective_msg,
            primary_agent=primary,
            supporting_agents=supporting,
            history=list(state.get("history") or []),
            entities=dict(state.get("entities") or {}),
            chat_model=decomposer_model,
        )
        has_wave2 = any(bool(t.get("depends_on")) for t in subtasks)
        trace_label = (
            f"task_decompose({mode}:n={len(subtasks)}{':dag2' if has_wave2 else ''})"
        )
        return {
            "subtasks": subtasks,
            "task_decompose_mode": mode,
            "pending_wave_tasks": [],
            "wave_round": 1,
            "graph_trace": [trace_label],
        }

    return task_decompose_node


def make_wave_gate_node() -> Callable[[ZhiLuGraphState], Any]:
    """
    DAG 两波依赖汇合门控节点：
      - Wave 1 全部并行 Agent 跑完后汇聚到此；
      - 若 subtasks 中存在依赖 Wave 1 结论的未执行任务且 wave_round < 2：
        保留全部 Wave 1 响应不清空，把对应前置专家输出拼成 upstream_context，触发 Wave 2 接力；
      - 否则清空 pending_wave_tasks，放行进入 composer 融合所有成果。
    """

    async def wave_gate_node(state: ZhiLuGraphState) -> Dict[str, Any]:
        subtasks = list(state.get("subtasks") or [])
        wave_round = int(state.get("wave_round", 1))
        responses = list(state.get("agent_responses") or [])

        if not subtasks or wave_round >= 2:
            return {
                "pending_wave_tasks": [],
                "graph_trace": ["wave_gate(done)"],
            }

        completed_ids = {
            str(r.get("task_id") or r.get("agent_type") or "")
            for r in responses
            if r.get("task_id") or r.get("agent_type")
        }
        completed_outputs: Dict[str, Tuple[str, str, bool]] = {}
        for r in responses:
            tid = str(r.get("task_id") or r.get("agent_type") or "")
            if tid:
                completed_outputs[tid] = (
                    str(r.get("agent_type", "specialist")),
                    str(r.get("content", "")).strip(),
                    bool(r.get("success", True)),
                )

        ready_next, _ = partition_wave_tasks(subtasks, completed_ids)
        if not ready_next:
            return {
                "pending_wave_tasks": [],
                "graph_trace": ["wave_gate(done)"],
            }

        enriched_wave2: List[Dict[str, Any]] = []
        for task in ready_next:
            dep_blocks: List[str] = []
            for dep_id in task.get("depends_on") or []:
                dep_info = completed_outputs.get(str(dep_id))
                if dep_info:
                    dep_agent, dep_content, dep_ok = dep_info
                    if dep_ok and dep_content:
                        dep_blocks.append(
                            f"[前置专家分析结论（{dep_agent} / {dep_id}）]\n{dep_content[:1200]}"
                        )
                    elif not dep_ok:
                        dep_blocks.append(
                            f"[前置模块提示（{dep_agent} / {dep_id}）] 前置分析模块暂不可用，请基于学生原始问题直接独立完成本阶段指导。"
                        )
            enriched = dict(task)
            enriched["upstream_context"] = "\n\n".join(dep_blocks)
            enriched_wave2.append(enriched)

        return {
            "pending_wave_tasks": enriched_wave2,
            "wave_round": wave_round + 1,
            "graph_trace": [f"wave_gate(wave2:{len(enriched_wave2)})"],
        }

    return wave_gate_node


def make_reflection_recall_node(
    get_reflection_memory: Callable[[], Optional[Any]],
) -> Callable[[ZhiLuGraphState], Any]:
    """
    Reflexion 答前经验召回节点：
      - 按 primary_agent 从 ReflectionMemory 召回高相似度（>= 0.78）已验证教训（最多 2 条）
      - 同时将本轮反思/纠偏产生的 negative_constraints 与 reflection_note 注入上下文
    """

    async def reflection_recall_node(state: ZhiLuGraphState) -> Dict[str, Any]:
        primary = state.get("primary_agent") or "general"
        base_context = _merge_context_parts(
            state.get("memory_context"),
            state.get("context"),
            state.get("rag_context"),
        )
        recalled_texts: List[str] = list(state.get("recalled_lessons") or [])

        if primary != "escalation" and state.get("enable_reflexion", True):
            reflection_mem = get_reflection_memory()
            if reflection_mem is not None and not recalled_texts:
                query = state.get("effective_message") or state.get("message", "")
                entities = state.get("entities") or {}
                subject = (entities.get("subject") or [None])[0]
                try:
                    lessons = await reflection_mem.recall_lessons_async(
                        query=query,
                        agent_type=primary,
                        subject=subject,
                        top_k=2,
                        min_score=0.78,
                    )
                    recalled_texts = [l.lesson for l in lessons if l.lesson]
                except Exception as ex:
                    logger.warning("召回 Reflexion 历史经验失败，跳过: %s", ex)

        extra_blocks: List[str] = []
        if recalled_texts:
            lines = "\n".join(f"- {lesson}" for lesson in recalled_texts[:2])
            extra_blocks.append(f"[历史教学反思避坑经验]\n请优先遵守以下经过验证的历史教学避坑要点：\n{lines}")

        neg_constraints = [c for c in (state.get("negative_constraints") or []) if c]
        reflection_note = (state.get("reflection_note") or "").strip()
        if neg_constraints or reflection_note:
            c_lines = [f"- {c}" for c in neg_constraints]
            if reflection_note:
                c_lines.append(f"- 本轮改进指令：{reflection_note}")
            extra_blocks.append("[本轮反思纠偏硬约束]\n" + "\n".join(c_lines))

        merged = _merge_context_parts(base_context, *extra_blocks)
        trace_label = (
            f"reflection_recall(hits={len(recalled_texts)})"
            if recalled_texts
            else "reflection_recall"
        )
        return {
            "recalled_lessons": recalled_texts,
            "full_context": merged,
            "graph_trace": [trace_label],
        }

    return reflection_recall_node


def make_specialist_agent_node(
    orchestrator: Any,
    agent_type: Any,
    request_cls: type,
) -> Callable[[AgentDispatchInput], Any]:
    """为 7 大专职教育 Agent 各自生成独立命名节点（支持专属 sub_query、Wave 2 前置接力与 Send 并行扇出）。"""

    async def specialist_node(dispatch: AgentDispatchInput) -> Dict[str, Any]:
        dispatch_view: Dict[str, Any] = dict(dispatch)
        sub_query = (dispatch.get("sub_query") or "").strip()
        if sub_query:
            dispatch_view["message"] = sub_query

        extra_ctx_parts: List[str] = []
        upstream_ctx = (dispatch.get("upstream_context") or "").strip()
        if upstream_ctx:
            extra_ctx_parts.append(upstream_ctx)
        if dispatch.get("include_raw_material") and dispatch.get("raw_material"):
            raw_mat = str(dispatch.get("raw_material", "")).strip()
            if raw_mat and raw_mat not in sub_query:
                extra_ctx_parts.append(f"[学生原始长材料（只读参考）]\n{raw_mat[:2000]}")
        if extra_ctx_parts:
            dispatch_view["full_context"] = _merge_context_parts(
                dispatch.get("full_context") or dispatch.get("context"),
                *extra_ctx_parts,
            )

        req = state_to_request(dispatch_view, request_cls)
        response = await orchestrator._execute(req, agent_type)

        content = response.content
        approval_note = (dispatch.get("approval_note") or "").strip()
        if approval_note and agent_type.value == "escalation":
            content = f"{content}\n\n[教研/班主任审批备注]：{approval_note}"

        task_id = str(dispatch.get("task_id") or response.agent_type.value)
        payload: AgentExecutionPayload = {
            "task_id": task_id,
            "sub_query": sub_query or req.message,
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


# ── Reflexion 两级漏斗偏差检查（硬指标前置 + 按需轻量 LLM 二元 Checklist）───────

_INTERNAL_LEAK_TOKENS = (
    "KnowledgeQAAgent",
    "HomeworkTutorAgent",
    "StudyPlanAgent",
    "ExamConsultAgent",
    "CourseRecommendAgent",
    "GeneralAgent",
    "EscalationAgent",
    "ResponseComposer",
)

_DIRECT_HOMEWORK_DUMP_PHRASES = (
    "最终答案是",
    "完整答案如下",
    "直接抄答案",
    "标准答案：",
)

_SOCRATIC_GUIDANCE_CUES = ("?", "？", "试着", "思考", "下一步", "提示", "先看", "觉得")


def _run_hard_quality_rules(state: ZhiLuGraphState) -> Tuple[bool, str, str, str, str]:
    """
    第一级硬性确定性指标（0 Token，毫秒级）：
      返回 (passed, failure_reason, fix_instruction, retry_target, patched_response)
    """
    primary = state.get("primary_agent") or "general"
    response = (state.get("final_response") or "").strip()

    if primary == "escalation":
        return True, "", "", "", response

    # 1. 空回复 / 极短异常回复 / 未闭合代码块
    if len(response) < 15:
        return (
            False,
            "incomplete_output",
            "上一轮回复内容过短或不完整，请正面完整回答学生的核心问题。",
            "router",
            response,
        )
    if response.count("```") % 2 != 0:
        return (
            False,
            "incomplete_output",
            "上一轮回复的代码块未正确闭合，请重新生成结构完整、格式规范的回复。",
            "router",
            response,
        )

    # 2. 泄露内部 Agent 类名
    leaked = [tok for tok in _INTERNAL_LEAK_TOKENS if tok in response]
    if leaked:
        return (
            False,
            "policy_violation",
            f"上一轮回复泄露了内部系统角色名（{', '.join(leaked)}），请用自然统一的导师语气重新回答，禁止提及内部 Agent 名称。",
            "router",
            response,
        )

    # 3. 作业辅导苏格拉底硬规范（禁止首轮直接吐最终答案且无启发引导）
    if primary == "homework_tutor":
        dumps_answer = any(p in response for p in _DIRECT_HOMEWORK_DUMP_PHRASES)
        has_guidance = any(c in response for c in _SOCRATIC_GUIDANCE_CUES)
        if dumps_answer and not has_guidance:
            return (
                False,
                "policy_violation",
                "作业辅导严禁首轮直接抛出最终答案，请改用苏格拉底启发式拆解题干，给 1-2 步关键提示并向学生提出思考问题。",
                "router",
                response,
            )

    # 4. RAG 质量门槛：检索失败/降级/极低相关度时自动触发跨层放宽重检
    if (
        state.get("rag_attempted")
        and not state.get("skip_rag")
        and not state.get("rag_relaxed")
    ):
        top_score = float(state.get("rag_top_score", 0.0) or 0.0)
        kb_used = bool(state.get("knowledge_used", False))
        fallback_used = bool(state.get("rag_fallback_used", False))
        if fallback_used or not kb_used or (0.0 < top_score < 0.45):
            return (
                False,
                "rag_miss",
                "上一轮指定分层知识库未命中高相关片段，请放宽知识层与学科过滤做跨层重检后再精准作答。",
                "rag",
                response,
            )

    # 5. 考纲合规免责声明确定性补齐（0 Token，无需重试）
    patched = response
    if primary == "exam_consult" and "官方" not in patched and "公告" not in patched:
        patched = f"{patched}\n\n注：具体年度考纲细节、时间与政策请以官方最新公告为准。"

    return True, "", "", "", patched


def _should_invoke_llm_critic(state: ZhiLuGraphState) -> bool:
    """仅对灰色地带或高价值请求触发第二级轻量 LLM 语义裁判（控制触发率）。"""
    if state.get("retry_count", 0) >= state.get("max_retries", 1):
        return False
    intent_conf = float(state.get("intent_confidence", 1.0))
    rag_score = float(state.get("rag_top_score", 0.0) or 0.0)
    is_multi = len(state.get("supporting_agents") or []) > 0
    is_correction = bool(state.get("is_correction_turn", False))
    return (
        (0.50 <= intent_conf < 0.75)
        or (0.45 <= rag_score < 0.65)
        or is_multi
        or is_correction
    )


def make_quality_gate_node(orchestrator: Any) -> Callable[[ZhiLuGraphState], Any]:
    """两级漏斗偏差检查节点：第一级硬性指标 + 第二级按需轻量二元 Checklist LLM 裁判。"""

    async def quality_gate_node(state: ZhiLuGraphState) -> Dict[str, Any]:
        if not state.get("enable_reflexion", True):
            return {
                "quality_passed": True,
                "graph_trace": ["quality_gate(disabled)"],
            }

        passed, reason, fix_inst, retry_target, patched = _run_hard_quality_rules(state)
        if not passed:
            return {
                "quality_passed": False,
                "quality_trigger_source": "hard_rule",
                "quality_failure_reason": reason,
                "quality_fix_instruction": fix_inst,
                "quality_retry_target": retry_target,
                "graph_trace": [f"quality_gate(hard_fail:{reason})"],
            }

        updates: Dict[str, Any] = {}
        if patched != (state.get("final_response") or "").strip():
            updates["final_response"] = patched

        # 第二级：按需触发轻量 LLM 二元 Checklist 语义裁判
        critic_model = getattr(orchestrator, "_critic_chat_model", None)
        if critic_model is not None and _should_invoke_llm_critic(state):
            prompt = (
                "你是教育辅导质量快速质检员。请对 AI 导师回答做严格二元 Checklist 核验，只返回 JSON。\n"
                f"学生提问：{state.get('message', '')}\n"
                f"目标角色：{state.get('primary_agent', 'general')}\n"
                f"AI 回复：{patched[:1200]}\n\n"
                "返回 JSON 格式：\n"
                '{"answers_core_question": true/false, "covers_all_sub_intents": true/false, '
                '"matches_student_level": true/false, '
                '"failure_reason": "none|off_topic|missing_part|style_mismatch|rag_miss", '
                '"fix_instruction": "若未通过给出一句可执行改进指令，通过则为空字符串"}'
            )
            try:
                ai_msg = await critic_model.ainvoke([HumanMessage(content=prompt)])
                raw = extract_langchain_text(getattr(ai_msg, "content", ""))
                s, e = raw.find("{"), raw.rfind("}") + 1
                data = json.loads(raw[s:e]) if s != -1 and e > s else {}
                ok = (
                    bool(data.get("answers_core_question", True))
                    and bool(data.get("covers_all_sub_intents", True))
                    and bool(data.get("matches_student_level", True))
                )
                if not ok:
                    f_reason = str(data.get("failure_reason", "off_topic") or "off_topic")
                    if f_reason == "none":
                        f_reason = "off_topic"
                    f_fix = str(
                        data.get("fix_instruction", "")
                        or "请更精准回应学生核心提问并覆盖所有子诉求。"
                    )
                    target = "rag" if f_reason == "rag_miss" and not state.get("rag_relaxed") else "router"
                    return {
                        **updates,
                        "quality_passed": False,
                        "quality_trigger_source": "llm_checklist",
                        "quality_failure_reason": f_reason,
                        "quality_fix_instruction": f_fix,
                        "quality_retry_target": target,
                        "graph_trace": [f"quality_gate(llm_fail:{f_reason})"],
                    }
            except Exception as ex:
                logger.warning("轻量 LLM 质检裁判调用失败，按硬规则放行: %s", ex)

        return {
            **updates,
            "quality_passed": True,
            "graph_trace": ["quality_gate(pass)"],
        }

    return quality_gate_node


def _deterministic_generalized_lesson(state: ZhiLuGraphState) -> str:
    """在离线或无独立反思 LLM 时，按失败类型生成脱敏泛化的可复用教训。"""
    primary = state.get("primary_agent") or "general"
    reason = state.get("quality_failure_reason") or "off_topic"
    entities = state.get("entities") or {}
    subject = (entities.get("subject") or ["对应学科"])[0]
    topic = (entities.get("topic") or ["核心知识点"])[0]

    templates = {
        "rag_miss": f"处理「{subject}-{topic}」相关提问时，若默认知识层召回相关度偏低，应放宽层与学科过滤做跨层补充后再作答。",
        "policy_violation": (
            f"在 {primary} 场景解答「{subject}」问题时，必须严格遵守角色合规边界（作业辅导坚持启发提问不直接吐完整答案，且不得泄露内部 Agent 名称）。"
        ),
        "incomplete_output": f"回答「{subject}-{topic}」问题时必须确保结构完整、代码块/公式闭合且正面回应核心诉求。",
        "missing_part": f"面对复合教育诉求时，必须同时覆盖主次两个子问题（如先答疑解惑再给学习规划/课程建议），不可漏答后半段。",
        "style_mismatch": f"讲解「{subject}-{topic}」时应先给直观类比与核心结论，再补充严谨推导，避免过于抽象导致学生听不懂。",
    }
    return templates.get(
        reason,
        f"解答「{subject}-{topic}」问题时应紧扣学生真实焦点直击核心概念与步骤，避免答非所问。",
    )


def make_reflect_node(orchestrator: Any) -> Callable[[ZhiLuGraphState], Any]:
    """
    Reflexion 反思节点：
      - 保存首轮初稿 first_draft_response
      - 生成当场改进指令（reflection_note）与跨会话泛化教训（generalized_lesson）
      - 重置 agent_responses=None 并递增 retry_count，准备回流重试
    """

    async def reflect_node(state: ZhiLuGraphState) -> Dict[str, Any]:
        first_draft = state.get("first_draft_response") or state.get("final_response", "")
        reason = state.get("quality_failure_reason") or "off_topic"
        fix_inst = (state.get("quality_fix_instruction") or "").strip()
        generalized = _deterministic_generalized_lesson(state)

        critic_model = getattr(orchestrator, "_critic_chat_model", None)
        if critic_model is not None:
            prompt = (
                "你是 Reflexion 教学反思提炼器。请针对本次未达标的 AI 导师初稿，输出 JSON（不要其他文字）：\n"
                f"学生提问：{state.get('message', '')}\n"
                f"初稿回答：{first_draft[:800]}\n"
                f"失败原因：{reason}\n"
                f"质检建议：{fix_inst}\n\n"
                "要求：\n"
                "1. fix_instruction：给下一轮重试的具体可执行修改指令（1-2 句）\n"
                "2. generalized_lesson：提炼 1 条不含具体题目数字/隐私信息的通用教学避坑原则，供未来相似问题复用\n"
                'JSON 格式：{"fix_instruction": "...", "generalized_lesson": "..."}'
            )
            try:
                ai_msg = await critic_model.ainvoke([HumanMessage(content=prompt)])
                raw = extract_langchain_text(getattr(ai_msg, "content", ""))
                s, e = raw.find("{"), raw.rfind("}") + 1
                data = json.loads(raw[s:e]) if s != -1 and e > s else {}
                if isinstance(data.get("fix_instruction"), str) and data["fix_instruction"].strip():
                    fix_inst = data["fix_instruction"].strip()
                if isinstance(data.get("generalized_lesson"), str) and data["generalized_lesson"].strip():
                    generalized = data["generalized_lesson"].strip()
            except Exception as ex:
                logger.warning("LLM 反思教训提炼失败，使用确定性模板: %s", ex)

        if not fix_inst:
            fix_inst = generalized

        neg_constraints = list(state.get("negative_constraints") or [])
        neg_constraints.append(f"避免重犯上一轮错误（{reason}）：{fix_inst}")

        retry_target = state.get("quality_retry_target") or ("rag" if reason == "rag_miss" else "router")
        next_retry = int(state.get("retry_count", 0)) + 1

        return {
            "first_draft_response": first_draft,
            "reflection_note": fix_inst,
            "generalized_lesson": generalized,
            "negative_constraints": neg_constraints,
            "rag_relaxed": bool(state.get("rag_relaxed")) or (retry_target == "rag"),
            "retry_count": next_retry,
            "subtasks": [],
            "pending_wave_tasks": [],
            "wave_round": 0,
            "agent_responses": None,  # 清空上一轮并行响应，避免重试结果与旧草稿混在一起
            "graph_trace": [f"reflect(retry={next_retry}->{retry_target})"],
        }

    return reflect_node


def make_memory_write_node(
    get_memory_manager: Callable[[], Optional[Any]],
    get_reflection_memory: Callable[[], Optional[Any]],
    get_bad_case_store: Callable[[], Optional[Any]],
) -> Callable[[ZhiLuGraphState], Any]:
    """
    图出口写记忆与 Reflexion 沉淀节点：
      1. 复用 MemoryManager 写回工作记忆 & 异步更新学情画像；
      2. 防毒护栏：仅当反思重试后通过 quality_gate 时，才将泛化教训写入 ReflectionMemory（verified=True）；
      3. 按优先级异步记录 P1（被反思重试兜住的暗病）或 P0（重试后仍未通过的严重故障）到 BadCaseStore。
    """

    async def memory_write_node(state: ZhiLuGraphState) -> Dict[str, Any]:
        traces: List[str] = []

        # 1. 常规三层对话记忆写回 + 第二层跨轮任务状态同步与异步精炼
        memory = get_memory_manager()
        updated_task_state: Dict[str, Any] = dict(state.get("task_state") or {})
        if memory is None or state.get("skip_memory_write"):
            traces.append("memory_write(skipped)")
        else:
            try:
                user_id = state["user_id"]
                conv_id = state["conv_id"]
                user_msg = state.get("message", "")
                final_reply = state.get("final_response", "")
                await memory.add_message(user_id, conv_id, MsgRole.USER, user_msg)
                await memory.add_message(user_id, conv_id, MsgRole.ASSISTANT, final_reply)
                _spawn_background(memory.update_profile(user_id, conv_id), label="update_profile")

                # 第二层任务状态：0 Token 同步快路径更新（递增 version），再无锁后台异步精炼（CAS 校验防僵尸复活）
                sync_fn = getattr(memory, "sync_task_state_deterministic", None)
                needs_clarif = bool(state.get("needs_clarification", False))
                sec_blocked = bool(state.get("security_blocked", False))
                primary_ag = state.get("primary_agent") or "general"
                if callable(sync_fn):
                    updated_task_state = await sync_fn(
                        user_id=user_id,
                        conv_id=conv_id,
                        message=user_msg,
                        assistant_reply=final_reply,
                        intent=state.get("intent"),
                        primary_agent=primary_ag,
                        entities=dict(state.get("entities") or {}),
                        subtasks=list(state.get("subtasks") or []),
                        tools_used=list(state.get("tools_used") or []),
                        security_blocked=sec_blocked,
                        needs_clarification=needs_clarif,
                    )
                    if updated_task_state:
                        traces.append("task_state_updated")
                refine_fn = getattr(memory, "refine_task_state_with_llm", None)
                if callable(refine_fn) and updated_task_state:
                    _spawn_background(
                        refine_fn(
                            user_id=user_id,
                            conv_id=conv_id,
                            message=user_msg,
                            assistant_reply=final_reply,
                            intent=state.get("intent"),
                            primary_agent=primary_ag,
                            security_blocked=sec_blocked,
                            needs_clarification=needs_clarif,
                            expected_version=updated_task_state.get("version"),
                        ),
                        label="refine_task_state",
                    )

                traces.append("memory_write")
            except Exception as ex:
                logger.warning("memory_write 节点失败，忽略不影响回复: %s", ex)
                traces.append("memory_write(error_fallback)")

        # 2. Reflexion 经验沉淀与 Bad Case 记录
        retry_count = int(state.get("retry_count", 0))
        quality_passed = bool(state.get("quality_passed", True))
        lesson = (state.get("generalized_lesson") or "").strip()
        failure_reason = state.get("quality_failure_reason") or "unknown"
        trigger_source = state.get("quality_trigger_source") or "hard_rule"
        primary = state.get("primary_agent") or "general"
        entities = state.get("entities") or {}
        subject = (entities.get("subject") or ["通用"])[0]

        reflection_mem = get_reflection_memory()
        bad_case_store = get_bad_case_store()

        if retry_count > 0:
            if quality_passed:
                # 经验证有效的反思教训才写入跨会话 ReflectionMemory（防自我污染）
                if reflection_mem is not None and lesson:
                    try:
                        await reflection_mem.save_lesson_async(
                            agent_type=primary,
                            subject=subject,
                            query_pattern=state.get("message", ""),
                            failure_reason=failure_reason,
                            lesson=lesson,
                            verified=True,
                        )
                        traces.append("reflection_saved")
                    except Exception as ex:
                        logger.warning("保存 Reflexion 教训失败: %s", ex)

                if bad_case_store is not None:
                    try:
                        await bad_case_store.record_case_async(
                            priority="P1",
                            trigger_source=trigger_source,
                            failure_reason=failure_reason,
                            user_id=state.get("user_id", "student_01"),
                            conv_id=state.get("conv_id", ""),
                            request_id=state.get("request_id", ""),
                            message=state.get("message", ""),
                            intent=state.get("intent"),
                            primary_agent=primary,
                            supporting_agents=list(state.get("supporting_agents") or []),
                            first_draft_response=state.get("first_draft_response", ""),
                            final_response=state.get("final_response", ""),
                            fix_instruction=state.get("reflection_note", ""),
                            lesson=lesson,
                            graph_trace=list(state.get("graph_trace") or []) + traces,
                            tools_used=list(state.get("tools_used") or []),
                        )
                        traces.append("bad_case(P1)")
                    except Exception as ex:
                        logger.warning("记录 P1 Bad Case 失败: %s", ex)
            else:
                # 重试后仍失败：禁止污染反思经验库，直接升格 P0 Bad Case 留给人工排查
                if bad_case_store is not None:
                    try:
                        await bad_case_store.record_case_async(
                            priority="P0",
                            trigger_source=trigger_source,
                            failure_reason=failure_reason,
                            user_id=state.get("user_id", "student_01"),
                            conv_id=state.get("conv_id", ""),
                            request_id=state.get("request_id", ""),
                            message=state.get("message", ""),
                            intent=state.get("intent"),
                            primary_agent=primary,
                            supporting_agents=list(state.get("supporting_agents") or []),
                            first_draft_response=state.get("first_draft_response", ""),
                            final_response=state.get("final_response", ""),
                            fix_instruction=state.get("reflection_note", ""),
                            lesson="",
                            graph_trace=list(state.get("graph_trace") or []) + traces,
                            tools_used=list(state.get("tools_used") or []),
                        )
                        traces.append("bad_case(P0)")
                    except Exception as ex:
                        logger.warning("记录 P0 Bad Case 失败: %s", ex)

        return {
            "task_state": updated_task_state,
            "graph_trace": traces,
        }

    return memory_write_node
