"""
知路教育辅导平台 —— LangGraph StateGraph 拓扑构建器（含 Reflexion 有环反思闭环）

主图拓扑：
  START
    → input_guard（前置安全守卫：拦截 Prompt Injection / System Prompt 窃取 / 考场作弊）
    ├── [security_blocked] → END（短路拒答，跳过 Agent / 工具 / 记忆写入防污染）
    └── [safe]
          → memory_read（读三层学情记忆）
    → intent（三路融合意图识别 + CORRECTION 纠偏意图）
    ├── [needs_clarification] → clarification → memory_write → END
    ├── [intent == correction]
    │     → correction_diagnose（记录 P0 Bad Case + 区分歧义澄清/可行动纠偏）
    │     ├── [ambiguous] → clarification → memory_write → END
    │     └── [actionable] → rag（放宽检索）
    └── [normal]
          → rag（意图门控分层 RAG：Milvus 2.5 混合检索 + LLM 重排 + 熔断）
          → router（三层路由 + Monitor 性能降权 + 复合协作检测）
          ├── [escalation & require_human_approval] → human_approval (LangGraph interrupt) → task_decompose
          └── [normal] → task_decompose（按需复合任务拆解：单任务跳过，多 Agent 拆 sub_query + depends_on）
          → reflection_recall（从 Milvus 反思库召回历史避坑经验 + 注入负约束）
          → [Wave 1 Send 动态扇出：无依赖子任务并发执行]
                ├── agent_general          (含 ToolNode 子图)
                ├── agent_knowledge_qa     (含 ToolNode 子图)
                ├── agent_homework_tutor   (含 ToolNode 子图)
                ├── agent_study_plan       (含 ToolNode 子图)
                ├── agent_exam_consult     (含 ToolNode 子图)
                ├── agent_course_recommend (含 ToolNode 子图)
                └── agent_escalation       (非 LLM 确定性交接)
          → wave_gate（DAG 两波依赖汇合门控）
          ├── [存在 Wave 2 依赖子任务] → [Wave 2 Send 注入前置专家结论接力执行] → wave_gate
          └── [全部子任务完成] → composer（保留 Wave 1+2 全部成果融合汇总 / 单 Agent 透传）
          → quality_gate（两级漏斗偏差检查：硬指标 + 按需轻量 LLM 二元 Checklist）
          ├── [failed & retry_count < max_retries]
          │     → reflect（生成修改指令与泛化教训，清空 agent_responses）
          │     ├── [rag_miss] → rag（放宽跨层重检）
          │     └── [other]    → router（带负约束重试）
          └── [passed or exhausted]
                → memory_write（写回记忆 + 已验证教训入 ReflectionMemory + P0/P1 Bad Case 落盘）
                → END
"""
from __future__ import annotations

from collections import OrderedDict
import logging
import os
import time
from typing import Any, Callable, List, Optional

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

logger = logging.getLogger(__name__)


class BoundedMemorySaver(MemorySaver):
    """
    基于官方 LangGraph InMemorySaver 的有界 LRU + TTL 薄封装：
      - 限制内存中最多保留 max_threads 个线程检查点，超限按最久未使用淘汰，彻底根治长期运行 OOM；
      - 超过 ttl_seconds 未访问的已完成会话检查点自动清理。
    """

    def __init__(self, max_threads: int = 512, ttl_seconds: float = 3600.0):
        super().__init__()
        self._max_threads = max(16, int(max_threads))
        self._ttl_seconds = max(60.0, float(ttl_seconds))
        self._thread_access: OrderedDict[str, float] = OrderedDict()

    def _touch_and_evict(self, config: Any) -> None:
        configurable = (config or {}).get("configurable") if isinstance(config, dict) else None
        tid = str((configurable or {}).get("thread_id") or "")
        now = time.monotonic()
        if tid:
            self._thread_access[tid] = now
            self._thread_access.move_to_end(tid)

        # 淘汰过期或超容的旧 thread_id
        evict_ids: List[str] = []
        for old_tid, ts in list(self._thread_access.items()):
            if old_tid != tid and (now - ts > self._ttl_seconds):
                evict_ids.append(old_tid)
        for old_tid in evict_ids:
            self._evict_thread(old_tid)

        while len(self._thread_access) > self._max_threads:
            oldest_tid, _ = self._thread_access.popitem(last=False)
            self._evict_thread(oldest_tid)

    def _evict_thread(self, thread_id: str) -> None:
        self._thread_access.pop(thread_id, None)
        try:
            self.storage.pop(thread_id, None)
        except Exception:
            pass
        try:
            for key in [k for k in list(self.writes.keys()) if k and k[0] == thread_id]:
                self.writes.pop(key, None)
        except Exception:
            pass
        try:
            for key in [k for k in list(self.blobs.keys()) if k and k[0] == thread_id]:
                self.blobs.pop(key, None)
        except Exception:
            pass

    def put(self, config: Any, checkpoint: Any, metadata: Any, new_versions: Any) -> Any:
        out = super().put(config, checkpoint, metadata, new_versions)
        self._touch_and_evict(config)
        return out

    async def aput(self, config: Any, checkpoint: Any, metadata: Any, new_versions: Any) -> Any:
        out = await super().aput(config, checkpoint, metadata, new_versions)
        self._touch_and_evict(config)
        return out


def create_checkpointer() -> Any:
    """
    可插拔 LangGraph Checkpointer 工厂（LANGGRAPH_CHECKPOINTER=memory|sqlite|redis）：
      - memory（默认）：BoundedMemorySaver（有界 LRU/TTL，防 OOM）
      - sqlite：挂载官方 langgraph-checkpoint-sqlite（需安装）
      - redis：挂载官方 langgraph-checkpoint-redis（需 Redis 8 / Redis Stack）
    """
    mode = os.getenv("LANGGRAPH_CHECKPOINTER", "memory").strip().lower()
    if mode == "sqlite":
        try:
            import sqlite3
            from langgraph.checkpoint.sqlite import SqliteSaver  # type: ignore

            db_path = os.getenv("LANGGRAPH_SQLITE_PATH", "./data/eval/checkpoints.sqlite")
            os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
            conn = sqlite3.connect(db_path, check_same_thread=False)
            logger.info("LangGraph Checkpointer 已启用 SqliteSaver: %s", db_path)
            return SqliteSaver(conn)
        except Exception as ex:
            logger.warning("SqliteSaver 初始化失败，回退 BoundedMemorySaver: %s", ex)
    elif mode == "redis":
        try:
            from langgraph.checkpoint.redis import RedisSaver  # type: ignore

            redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
            saver = RedisSaver(redis_url=redis_url)
            saver.setup()
            logger.info("LangGraph Checkpointer 已启用 RedisSaver")
            return saver
        except Exception as ex:
            logger.warning("RedisSaver 初始化失败（需 Redis 8+/Redis Stack），回退 BoundedMemorySaver: %s", ex)

    max_threads = int(os.getenv("LANGGRAPH_CHECKPOINT_MAX_THREADS", "512") or "512")
    ttl_s = float(os.getenv("LANGGRAPH_CHECKPOINT_TTL_S", "3600") or "3600")
    return BoundedMemorySaver(max_threads=max_threads, ttl_seconds=ttl_s)

from agents.graph.nodes import (
    make_clarification_node,
    make_composer_node,
    make_correction_diagnose_node,
    make_human_approval_node,
    make_input_guard_node,
    make_intent_node,
    make_memory_read_node,
    make_memory_write_node,
    make_quality_gate_node,
    make_rag_node,
    make_reflect_node,
    make_reflection_recall_node,
    make_router_node,
    make_specialist_agent_node,
    make_task_decompose_node,
    make_wave_gate_node,
)
from agents.graph.state import AgentDispatchInput, ZhiLuGraphState


AGENT_NODE_PREFIX = "agent_"


def agent_node_name(agent_value: str) -> str:
    return f"{AGENT_NODE_PREFIX}{agent_value}"


def _build_dispatch_payload(
    state: ZhiLuGraphState,
    target_agent: str,
    is_primary: bool,
    *,
    task_id: str = "",
    sub_query: str = "",
    upstream_context: str = "",
    include_raw_material: bool = False,
) -> AgentDispatchInput:
    effective_msg = state.get("effective_message") or state.get("message", "")
    return {
        "request_id": state.get("request_id", ""),
        "user_id": state.get("user_id", "student_01"),
        "conv_id": state.get("conv_id", ""),
        "message": sub_query or effective_msg,
        "task_id": task_id or target_agent,
        "sub_query": sub_query or effective_msg,
        "upstream_context": upstream_context,
        "include_raw_material": bool(include_raw_material),
        "raw_material": effective_msg if include_raw_material else "",
        "full_context": state.get("full_context") or state.get("context") or "",
        "context": state.get("context") or "",
        "task_state": dict(state.get("task_state") or {}),
        "task_state_text": state.get("task_state_text") or "",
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
    get_reflection_memory: Optional[Callable[[], Optional[Any]]] = None,
    get_bad_case_store: Optional[Callable[[], Optional[Any]]] = None,
    checkpointer: Optional[Any] = None,
) -> Any:
    """构建并编译知路多 Agent + Reflexion LangGraph 编排状态图。"""
    all_agent_types = list(agent_type_enum)
    valid_agent_values = {a.value for a in all_agent_types}
    agent_node_names = [agent_node_name(a.value) for a in all_agent_types]

    _get_reflection_mem = get_reflection_memory or (lambda: None)
    _get_bad_case_store = get_bad_case_store or (lambda: None)

    builder = StateGraph(ZhiLuGraphState)

    # 1. 核心管线与 Reflexion 闭环节点
    builder.add_node("input_guard", make_input_guard_node(orchestrator))
    builder.add_node("memory_read", make_memory_read_node(get_memory_manager))
    builder.add_node("intent", make_intent_node(orchestrator, request_cls))
    builder.add_node("correction_diagnose", make_correction_diagnose_node(_get_bad_case_store))
    builder.add_node("clarification", make_clarification_node())
    builder.add_node("rag", make_rag_node(get_rag_tool_manager))
    builder.add_node("router", make_router_node(orchestrator, request_cls))
    builder.add_node("human_approval", make_human_approval_node(valid_agent_values))
    builder.add_node("task_decompose", make_task_decompose_node(orchestrator))
    builder.add_node("reflection_recall", make_reflection_recall_node(_get_reflection_mem))
    builder.add_node("wave_gate", make_wave_gate_node())
    builder.add_node(
        "composer",
        make_composer_node(orchestrator, agent_type_enum, agent_response_cls, request_cls),
    )
    builder.add_node("quality_gate", make_quality_gate_node(orchestrator))
    builder.add_node("reflect", make_reflect_node(orchestrator))
    builder.add_node(
        "memory_write",
        make_memory_write_node(get_memory_manager, _get_reflection_mem, _get_bad_case_store),
    )

    # 2. 7 大教育专职 Agent 独立节点（统一汇聚至 wave_gate 判断是否需要 Wave 2 接力）
    for agent_type in all_agent_types:
        node_name = agent_node_name(agent_type.value)
        builder.add_node(
            node_name,
            make_specialist_agent_node(orchestrator, agent_type, request_cls),
        )
        builder.add_edge(node_name, "wave_gate")

    # 3. 入口安全守卫与意图分支
    builder.add_edge(START, "input_guard")

    def route_after_input_guard(state: ZhiLuGraphState) -> str:
        if state.get("security_blocked"):
            return "blocked_end"
        return "memory_read"

    builder.add_conditional_edges(
        "input_guard",
        route_after_input_guard,
        {
            "blocked_end": END,
            "memory_read": "memory_read",
        },
    )
    builder.add_edge("memory_read", "intent")

    def route_after_intent(state: ZhiLuGraphState) -> str:
        if state.get("intent") == "correction":
            return "correction_diagnose"
        if state.get("needs_clarification"):
            return "clarification"
        return "rag"

    builder.add_conditional_edges(
        "intent",
        route_after_intent,
        {
            "correction_diagnose": "correction_diagnose",
            "clarification": "clarification",
            "rag": "rag",
        },
    )

    def route_after_correction(state: ZhiLuGraphState) -> str:
        if state.get("needs_clarification"):
            return "clarification"
        return "rag"

    builder.add_conditional_edges(
        "correction_diagnose",
        route_after_correction,
        {
            "clarification": "clarification",
            "rag": "rag",
        },
    )

    builder.add_edge("clarification", "memory_write")
    builder.add_edge("rag", "router")

    # 4. 路由 → 人工审批（可选 interrupt，已审批决断则跳过防二次挂起）→ 复合任务拆解 → 经验召回 → Wave 1 Send() 并行扇出
    def route_after_router(state: ZhiLuGraphState) -> str:
        primary = state.get("primary_agent") or "general"
        if (
            primary == "escalation"
            and state.get("require_human_approval")
            and not state.get("human_approval_decision")
        ):
            return "human_approval"
        return "task_decompose"

    builder.add_conditional_edges(
        "router",
        route_after_router,
        {
            "human_approval": "human_approval",
            "task_decompose": "task_decompose",
        },
    )
    builder.add_edge("human_approval", "task_decompose")
    builder.add_edge("task_decompose", "reflection_recall")

    def dispatch_agents_after_recall(state: ZhiLuGraphState) -> List[Send]:
        subtasks = list(state.get("subtasks") or [])
        wave1_tasks = [
            t for t in subtasks
            if not (t.get("depends_on") or [])
            and str(t.get("agent", "")) in valid_agent_values
        ]
        if wave1_tasks:
            return [
                Send(
                    agent_node_name(str(t["agent"])),
                    _build_dispatch_payload(
                        state,
                        str(t["agent"]),
                        bool(t.get("is_primary", False)),
                        task_id=str(t.get("task_id", "")),
                        sub_query=str(t.get("sub_query", "")),
                        include_raw_material=bool(t.get("include_raw_material", False)),
                    ),
                )
                for t in wave1_tasks
            ]

        primary = state.get("primary_agent") or "general"
        if primary not in valid_agent_values:
            primary = "general"
        supporting = list(state.get("supporting_agents") or [])

        targets: List[tuple[str, bool]] = [(primary, True)]
        for sup in supporting:
            if sup in valid_agent_values and sup != primary:
                targets.append((sup, False))

        return [
            Send(
                agent_node_name(target),
                _build_dispatch_payload(state, target, is_primary),
            )
            for target, is_primary in targets
        ]

    builder.add_conditional_edges(
        "reflection_recall",
        dispatch_agents_after_recall,
        agent_node_names,
    )

    def route_after_wave_gate(state: ZhiLuGraphState) -> Any:
        pending = [
            t
            for t in (state.get("pending_wave_tasks") or [])
            if str(t.get("agent", "")) in valid_agent_values
        ]
        if pending:
            return [
                Send(
                    agent_node_name(str(t["agent"])),
                    _build_dispatch_payload(
                        state,
                        str(t["agent"]),
                        bool(t.get("is_primary", False)),
                        task_id=str(t.get("task_id", "")),
                        sub_query=str(t.get("sub_query", "")),
                        upstream_context=str(t.get("upstream_context", "")),
                        include_raw_material=bool(t.get("include_raw_material", False)),
                    ),
                )
                for t in pending
            ]
        return "composer"

    builder.add_conditional_edges(
        "wave_gate",
        route_after_wave_gate,
        agent_node_names + ["composer"],
    )

    # 5. 生成后两级偏差检查与 Reflexion 反思回流环（严格限制 max_retries）
    builder.add_edge("composer", "quality_gate")

    def route_after_quality_gate(state: ZhiLuGraphState) -> str:
        if (
            not state.get("quality_passed", True)
            and int(state.get("retry_count", 0)) < int(state.get("max_retries", 1))
        ):
            return "reflect"
        return "memory_write"

    builder.add_conditional_edges(
        "quality_gate",
        route_after_quality_gate,
        {
            "reflect": "reflect",
            "memory_write": "memory_write",
        },
    )

    def route_after_reflect(state: ZhiLuGraphState) -> str:
        target = state.get("quality_retry_target") or "router"
        if target == "rag":
            return "rag"
        return "router"

    builder.add_conditional_edges(
        "reflect",
        route_after_reflect,
        {
            "rag": "rag",
            "router": "router",
        },
    )

    builder.add_edge("memory_write", END)

    compiled_checkpointer = checkpointer if checkpointer is not None else create_checkpointer()
    return builder.compile(checkpointer=compiled_checkpointer)
