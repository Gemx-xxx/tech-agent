"""
知路教育辅导平台 —— LangGraph StateGraph 拓扑构建器

主图拓扑：
  START
    → memory_read（读三层学情记忆）
    → intent（三路融合意图识别 + 教育实体提取）
    ├── [needs_clarification] → clarification → memory_write → END
    └── [normal]
          → rag（意图门控分层 RAG：Milvus 2.5 混合检索 + LLM 重排 + 熔断）
          → router（三层路由 + Monitor 性能降权 + 复合协作检测）
          ├── [escalation & require_human_approval]
          │     → human_approval (LangGraph interrupt)
          │     → 选定专职 Agent 节点 (escalation 或重定向 Agent)
          └── [Send 动态扇出：单 Agent 或多 Agent 并行协作]
                ├── agent_general          (含 ToolNode 子图)
                ├── agent_knowledge_qa     (含 ToolNode 子图)
                ├── agent_homework_tutor   (含 ToolNode 子图)
                ├── agent_study_plan       (含 ToolNode 子图)
                ├── agent_exam_consult     (含 ToolNode 子图)
                ├── agent_course_recommend (含 ToolNode 子图)
                └── agent_escalation       (非 LLM 确定性交接)
          → composer（多 Agent 融合汇总 / 单 Agent 透传）
          → memory_write（写回工作/情景记忆 + 异步学情画像更新）
          → END
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Union

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from agents.graph.nodes import (
    make_clarification_node,
    make_composer_node,
    make_human_approval_node,
    make_intent_node,
    make_memory_read_node,
    make_memory_write_node,
    make_rag_node,
    make_router_node,
    make_specialist_agent_node,
)
from agents.graph.state import AgentDispatchInput, ZhiLuGraphState


AGENT_NODE_PREFIX = "agent_"


def agent_node_name(agent_value: str) -> str:
    return f"{AGENT_NODE_PREFIX}{agent_value}"


def _build_dispatch_payload(
    state: ZhiLuGraphState,
    target_agent: str,
    is_primary: bool,
) -> AgentDispatchInput:
    return {
        "request_id": state.get("request_id", ""),
        "user_id": state.get("user_id", "student_01"),
        "conv_id": state.get("conv_id", ""),
        "message": state.get("message", ""),
        "full_context": state.get("full_context") or state.get("context") or "",
        "context": state.get("context") or "",
        "history": list(state.get("history") or []),
        "intent": state.get("intent"),
        "intent_group": state.get("intent_group"),
        "urgency": state.get("urgency"),
        "intent_confidence": float(state.get("intent_confidence", 1.0)),
        "entities": dict(state.get("entities") or {}),
        "target_agent": target_agent,
        "is_primary": is_primary,
        "approval_note": state.get("approval_note", ""),
    }


def build_zhilu_graph(
    *,
    orchestrator: Any,
    agent_type_enum: type,
    agent_response_cls: type,
    request_cls: type,
    get_memory_manager: Callable[[], Optional[Any]],
    get_rag_tool_manager: Callable[[], Optional[Any]],
    checkpointer: Optional[Any] = None,
) -> Any:
    """构建并编译知路多 Agent LangGraph 编排状态图。"""
    all_agent_types = list(agent_type_enum)
    valid_agent_values = {a.value for a in all_agent_types}
    agent_node_names = [agent_node_name(a.value) for a in all_agent_types]

    builder = StateGraph(ZhiLuGraphState)

    # 1. 核心管线节点
    builder.add_node("memory_read", make_memory_read_node(get_memory_manager))
    builder.add_node("intent", make_intent_node(orchestrator, request_cls))
    builder.add_node("clarification", make_clarification_node())
    builder.add_node("rag", make_rag_node(get_rag_tool_manager))
    builder.add_node("router", make_router_node(orchestrator, request_cls))
    builder.add_node("human_approval", make_human_approval_node(valid_agent_values))
    builder.add_node(
        "composer",
        make_composer_node(orchestrator, agent_type_enum, agent_response_cls, request_cls),
    )
    builder.add_node("memory_write", make_memory_write_node(get_memory_manager))

    # 2. 7 大教育专职 Agent 独立节点
    for agent_type in all_agent_types:
        node_name = agent_node_name(agent_type.value)
        builder.add_node(
            node_name,
            make_specialist_agent_node(orchestrator, agent_type, request_cls),
        )
        builder.add_edge(node_name, "composer")

    # 3. 主链路边
    builder.add_edge(START, "memory_read")
    builder.add_edge("memory_read", "intent")

    def route_after_intent(state: ZhiLuGraphState) -> str:
        if state.get("needs_clarification"):
            return "clarification"
        return "rag"

    builder.add_conditional_edges(
        "intent",
        route_after_intent,
        {
            "clarification": "clarification",
            "rag": "rag",
        },
    )
    builder.add_edge("clarification", "memory_write")
    builder.add_edge("rag", "router")

    # 4. 路由扇出：支持人工审批中断或 Send() 动态并行派发给任意专职 Agent 组合
    def route_after_router(state: ZhiLuGraphState) -> Union[str, List[Send]]:
        primary = state.get("primary_agent") or "general"
        supporting = list(state.get("supporting_agents") or [])

        if primary == "escalation" and state.get("require_human_approval"):
            return "human_approval"

        targets: List[tuple[str, bool]] = [(primary, True)]
        for sup in supporting:
            if sup in valid_agent_values and sup != primary:
                targets.append((sup, False))

        return [
            Send(
                agent_node_name(target if target in valid_agent_values else "general"),
                _build_dispatch_payload(state, target, is_primary),
            )
            for target, is_primary in targets
        ]

    builder.add_conditional_edges(
        "router",
        route_after_router,
        ["human_approval", *agent_node_names],
    )

    def route_after_human_approval(state: ZhiLuGraphState) -> List[Send]:
        target = state.get("approval_redirect_agent") or "escalation"
        if target not in valid_agent_values:
            target = "general"
        return [Send(agent_node_name(target), _build_dispatch_payload(state, target, True))]

    builder.add_conditional_edges(
        "human_approval",
        route_after_human_approval,
        agent_node_names,
    )

    builder.add_edge("composer", "memory_write")
    builder.add_edge("memory_write", END)

    compiled_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=compiled_checkpointer)
