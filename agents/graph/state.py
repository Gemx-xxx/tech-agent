"""
知路教育辅导平台 —— LangGraph 全局编排状态定义（含 Reflexion 反思环与纠偏状态）

所有字段均为 JSON 可序列化基础类型，确保与 MemorySaver / RedisSaver / PostgresSaver
等 LangGraph Checkpointer 完全兼容，支持 interrupt() 暂停与 Command(resume=...) 恢复。
"""
from __future__ import annotations

from typing import Annotated, Any, Dict, List, Optional, TypedDict


def _append_or_reset(
    left: Optional[List[Any]],
    right: Optional[List[Any]],
) -> List[Any]:
    """
    并行分支（Send fan-out）安全合并 reducer：
      - 传入 None 表示清空（用于同 thread_id 新一轮或 Reflexion 重试前重置）
      - 传入 list 时按顺序拼接
    """
    if right is None:
        return []
    return list(left or []) + list(right)


class AgentExecutionPayload(TypedDict, total=False):
    """单个专职 Agent 节点写入共享状态的标准化结果。"""

    task_id: str
    sub_query: str
    agent_type: str
    content: str
    success: bool
    confidence: float
    latency_ms: float
    escalate: bool
    tools_used: List[str]
    tool_traces: List[Dict[str, Any]]
    is_primary: bool


class ZhiLuGraphState(TypedDict, total=False):
    """知路多 Agent LangGraph 编排状态（覆盖主链路、人工审批与 Reflexion 闭环）。"""

    # ── 请求基础信息 ──────────────────────────────────────────────────────────
    request_id: str
    user_id: str
    conv_id: str
    thread_id: str
    message: str
    effective_message: str           # 纠偏场景下融合上一轮主题后的检索/路由文本

    # ── 第二层：跨轮结构化任务状态（Task State，确定性直读，高于 Memory/RAG）───
    task_state: Dict[str, Any]
    task_state_text: str

    # ── 上下文与记忆 ──────────────────────────────────────────────────────────
    context: str                     # 调用方预填上下文（可选）
    memory_context: str              # memory_read 节点读取的三层学情记忆文本
    rag_context: str                 # rag 节点检索的分层知识库片段文本
    full_context: str                # 合并后的完整上下文（记忆 + 知识库 + 反思经验/负约束）
    history: List[Dict[str, str]]    # 最近工作记忆对话历史

    # ── 意图识别与教育参数 ────────────────────────────────────────────────────
    intent: Optional[str]
    intent_group: Optional[str]
    urgency: Optional[str]
    intent_confidence: float
    intent_source_scores: Dict[str, float]
    entities: Dict[str, List[str]]

    # ── 意图门控分层 RAG 元信息 ───────────────────────────────────────────────
    knowledge_used: bool
    knowledge_layer: Optional[str]
    rag_attempted: bool
    rag_relaxed: bool
    rag_top_score: float
    rag_fallback_used: bool

    # ── 路由与多 Agent 协作决策 ───────────────────────────────────────────────
    needs_clarification: bool
    clarification_message: str
    primary_agent: Optional[str]
    supporting_agents: List[str]
    routing_reason: str
    routing_confidence: float

    # ── 复合任务拆解与 DAG 两波调度（Wave 1 并行 -> Wave 2 依赖接力）──────────
    enable_task_decompose: bool
    subtasks: List[Dict[str, Any]]
    task_decompose_mode: str         # "single_bypass" | "llm_decomposed" | "fallback_broadcast"
    pending_wave_tasks: List[Dict[str, Any]]
    wave_round: int

    # ── 人工审批（LangGraph interrupt）────────────────────────────────────────
    require_human_approval: bool
    human_approval_decision: Optional[Dict[str, Any]]
    approval_redirect_agent: Optional[str]
    approval_note: str

    # ── Reflexion 反思自检、经验召回与纠偏状态 ────────────────────────────────
    enable_reflexion: bool
    is_correction_turn: bool
    recalled_lessons: List[str]
    negative_constraints: List[str]
    excluded_agents: List[str]
    reflection_note: str
    generalized_lesson: str
    first_draft_response: str
    retry_count: int
    max_retries: int
    quality_passed: bool
    quality_failure_reason: str
    quality_trigger_source: str
    quality_fix_instruction: str
    quality_retry_target: str        # "rag" | "router" | ""

    # ── 并行 Agent 执行结果汇总（Send 扇出 reducer）────────────────────────────
    agent_responses: Annotated[List[AgentExecutionPayload], _append_or_reset]

    # ── 最终输出与可观测轨迹 ──────────────────────────────────────────────────
    final_response: str
    escalated: bool
    active_agent_types: List[str]
    tools_used: List[str]
    tool_traces: List[Dict[str, Any]]
    graph_trace: Annotated[List[str], _append_or_reset]

    # ── 前置安全守卫（Input Guardrail）────────────────────────────────────────
    enable_input_guard: bool
    security_blocked: bool
    security_block_category: str
    security_block_reason: str

    # ── 节点执行开关（兼容仅运行编排层与完整链路两种入口）─────────────────────
    skip_memory_read: bool
    skip_memory_write: bool
    skip_rag: bool


class AgentDispatchInput(TypedDict, total=False):
    """Send() 派发给单个专职 Agent 节点的输入视图。"""

    request_id: str
    user_id: str
    conv_id: str
    message: str
    task_id: str
    sub_query: str
    upstream_context: str
    include_raw_material: bool
    raw_material: str
    full_context: str
    context: str
    task_state: Dict[str, Any]
    task_state_text: str
    history: List[Dict[str, str]]
    intent: Optional[str]
    intent_group: Optional[str]
    urgency: Optional[str]
    intent_confidence: float
    entities: Dict[str, List[str]]
    target_agent: str
    is_primary: bool
    approval_note: str
