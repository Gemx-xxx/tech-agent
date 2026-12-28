"""
知路教育辅导平台 —— 基于 LangGraph 的多 Agent 协同编排与三层路由

架构策略（局部替换编排层，复用既有核心 Service）：
  - 编排引擎：LangGraph StateGraph + Send() 并行扇出 + ToolNode + interrupt() 人工审批 + MemorySaver
  - 保留复用：
      * core/intent_recognizer.py    → 封装为 intent 节点
      * mcp/tool_manager.py & kb     → 封装为 rag 节点 + 共享 search_knowledge_base 工具
      * memory/conversation_memory   → 封装为 memory_read / memory_write 入口出口节点
      * monitor/ & evaluation/       → 原样保留，通过 get_stats / update_routing_penalties 闭环

7 大专职教育 Agent（均为 LangGraph 独立命名节点，内置 Agent ⇄ ToolNode 子图）：
  1. GeneralAgent          通用学习导诊与学情分流
  2. KnowledgeQAAgent      知识点答疑专家（概念讲解、公式推导、对比辨析）
  3. HomeworkTutorAgent    作业辅导导师（苏格拉底分步启发、错因诊断）
  4. StudyPlanAgent        学习计划规划师（阶段日程、艾宾浩斯复盘）
  5. ExamConsultAgent      考试咨询顾问（考纲分值、高频考点、冲刺策略）
  6. CourseRecommendAgent  课程推荐顾问（按基础选课、四阶段进阶路径）
  7. EscalationAgent       人工教研/班主任升级节点（非 LLM 确定性交接 + 可选 interrupt 人工审批）
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import Enum
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from anthropic import AsyncAnthropic
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from agents.graph.agent_subgraph import run_agent_tool_subgraph
from agents.graph.builder import build_zhilu_graph
from agents.graph.nodes import parse_intent
from agents.graph.tools_adapter import validate_tool_input
from agents.tools import (
    AgentToolSpec,
    build_shared_rag_tools,
    course_recommend_tools,
    escalation_tools,
    exam_consult_tools,
    general_tools,
    homework_tutor_tools,
    knowledge_qa_tools,
    study_plan_tools,
)
from core.input_guard import InputGuard
from core.intent_recognizer import IntentCategory, IntentRecognizer, UrgencyLevel
from core.langchain_llm import build_chat_model, extract_langchain_text, resolve_llm_config
from core.llm_utils import extract_text_content
from core.task_decomposer import TaskDecomposer

logger = logging.getLogger(__name__)


# ── 数据结构 ──────────────────────────────────────────────────────────────────

class AgentType(Enum):
    GENERAL          = "general"           # 通用学习导诊
    KNOWLEDGE_QA     = "knowledge_qa"      # 知识点答疑
    HOMEWORK_TUTOR   = "homework_tutor"    # 作业辅导
    STUDY_PLAN       = "study_plan"        # 学习计划
    EXAM_CONSULT     = "exam_consult"      # 考试咨询
    COURSE_RECOMMEND = "course_recommend"  # 课程推荐
    ESCALATION       = "escalation"        # 人工教研/班主任升级


@dataclass(frozen=True)
class AgentProfile:
    role: str
    mission: str
    workflow: Tuple[str, ...]
    input_contract: Tuple[str, ...]
    output_contract: Tuple[str, ...]
    handoff_conditions: Tuple[str, ...] = ()
    tool_scope: Tuple[str, ...] = ()
    model: Optional[str] = None
    temperature: float = 0.2
    max_tokens: int = 1024


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        logger.warning("忽略非法浮点配置 %s=%r", name, os.getenv(name))
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        logger.warning("忽略非法整数配置 %s=%r", name, os.getenv(name))
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


@dataclass
class AgentStats:
    """Agent 运行时统计（滑动窗口 + 累计计数），供 Monitor 和路由决策使用。"""
    total:           int   = 0
    success:         int   = 0
    total_ms:        float = 0.0
    monitor_penalty: float = 0.0
    _recent_outcomes: deque[tuple[bool, float]] = field(
        default_factory=lambda: deque(maxlen=100),
        repr=False,
    )

    def record(self, ok: bool, latency_ms: float) -> None:
        self.total += 1
        if ok:
            self.success += 1
        self.total_ms += latency_ms
        self._recent_outcomes.append((ok, latency_ms))

    @property
    def success_rate(self) -> float:
        if self._recent_outcomes:
            return sum(1 for ok, _ in self._recent_outcomes if ok) / len(self._recent_outcomes)
        return self.success / self.total if self.total else 1.0

    @property
    def avg_ms(self) -> float:
        if self._recent_outcomes:
            return sum(ms for _, ms in self._recent_outcomes) / len(self._recent_outcomes)
        return self.total_ms / self.total if self.total else 0.0

    def routing_score(self) -> float:
        latency_score = 1.0 / (1.0 + self.avg_ms / 1000)
        base_score = self.success_rate * 0.7 + latency_score * 0.3
        return base_score * max(0.0, 1.0 - self.monitor_penalty)


@dataclass
class AgentResponse:
    agent_type:  AgentType
    content:     str
    success:     bool
    confidence:  float = 1.0
    latency_ms:  float = 0.0
    escalate:    bool  = False
    tools_used:  List[str] = field(default_factory=list)
    tool_traces: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class Request:
    message:                str
    user_id:                str
    conv_id:                str
    context:                str = ""
    task_state:             Dict[str, Any] = field(default_factory=dict)
    task_state_text:        str = ""
    history:                Optional[List[Dict[str, str]]] = None
    entities:               Dict[str, List[str]] = field(default_factory=dict)
    intent:                 Optional[IntentCategory] = None
    intent_group:           Optional[str] = None
    urgency:                Optional[UrgencyLevel] = None
    intent_confidence:      float = 1.0
    request_id:             str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    require_human_approval: bool = False
    thread_id:              Optional[str] = None


@dataclass
class OrchestratorResult:
    request_id:           str
    response:             str
    agent_type:           AgentType
    intent:               Optional[IntentCategory]
    escalated:            bool  = False
    latency_ms:           float = 0.0
    agent_types:          List[AgentType] = field(default_factory=list)
    primary_agent:        Optional[AgentType] = None
    supporting_agents:    List[AgentType] = field(default_factory=list)
    tools_used:           List[str] = field(default_factory=list)
    tool_traces:          List[Dict[str, Any]] = field(default_factory=list)
    routing_reason:       str = ""
    routing_confidence:   float = 0.0
    # LangGraph 扩展元信息（均带安全默认值，保持完全向后兼容）
    graph_trace:          List[str] = field(default_factory=list)
    knowledge_used:       bool = False
    knowledge_layer:      Optional[str] = None
    intent_group:         str = "other"
    intent_confidence:    float = 0.0
    intent_source_scores: Dict[str, float] = field(default_factory=dict)
    entities:             Dict[str, List[str]] = field(default_factory=dict)
    interrupted:          bool = False
    interrupt_payload:    Optional[Dict[str, Any]] = None
    thread_id:            str = ""
    # Reflexion 反思自检与经验召回元信息
    reflexion_retried:       bool = False
    recalled_lessons:        List[str] = field(default_factory=list)
    reflection_lesson:       str = ""
    quality_passed:          bool = True
    # 前置安全守卫拦截元信息
    security_blocked:        bool = False
    security_block_category: str = ""
    # 复合任务拆解元信息
    decomposed_subtasks:     List[Dict[str, Any]] = field(default_factory=list)
    # 第二层：跨轮结构化任务状态快照
    task_state:              Dict[str, Any] = field(default_factory=dict)


@dataclass
class RoutingDecision:
    """一次请求的结构化路由决策。"""
    primary_agent:     AgentType
    supporting_agents: List[AgentType] = field(default_factory=list)
    reason:            str = ""
    confidence:        float = 0.0

    @property
    def agent_types(self) -> List[AgentType]:
        return [self.primary_agent] + self.supporting_agents

    @property
    def multi_agent(self) -> bool:
        return bool(self.supporting_agents)


# ── 基础 Agent（内部由 LangGraph Agent ⇄ ToolNode 子图驱动）───────────────────

class BaseAgent:
    """所有教育 Agent 的基类，封装 LangGraph ToolNode 子图、角色契约与动态 Skill 注入。"""

    agent_type: AgentType
    system_prompt: str
    profile: AgentProfile

    def __init__(
        self,
        client: Any,
        model: str,
        skill_manager: Optional[Any] = None,
        profile: Optional[AgentProfile] = None,
        chat_model: Optional[Any] = None,
    ):
        self._client = client
        self._chat_model = chat_model
        self.profile = profile or self.profile
        self._model = self.profile.model or model
        self._skill_manager = skill_manager
        self.stats = AgentStats()
        self._shared_tools: Dict[str, AgentToolSpec] = {}

    def get_tools(self) -> Dict[str, AgentToolSpec]:
        return dict(self._shared_tools)

    def set_shared_tools(self, tools: Optional[Dict[str, AgentToolSpec]]) -> None:
        self._shared_tools = dict(tools or {})

    async def handle(self, req: Request) -> AgentResponse:
        t0 = time.monotonic()
        try:
            # _call_llm 直接返回 (content, tools_used, tool_traces)，彻底消除共享实例并发数据竞争
            raw_out = await self._call_llm(req)
            if isinstance(raw_out, tuple) and len(raw_out) == 3:
                content, tools_used, tool_traces = raw_out
            else:
                content, tools_used, tool_traces = str(raw_out), [], []
            ms = (time.monotonic() - t0) * 1000
            self.stats.record(True, ms)
            escalate = self._needs_escalation(content)
            return AgentResponse(
                agent_type=self.agent_type,
                content=content,
                success=True,
                latency_ms=ms,
                escalate=escalate,
                tools_used=list(tools_used),
                tool_traces=list(tool_traces),
            )
        except Exception as ex:
            ms = (time.monotonic() - t0) * 1000
            self.stats.record(False, ms)
            logger.error("%s 处理失败: %s", self.agent_type.value, ex)
            return AgentResponse(
                agent_type=self.agent_type,
                content="抱歉，当前辅导模块暂时不可用，请稍后重试或联系班主任老师协助。",
                success=False,
                latency_ms=ms,
                tool_traces=[],
            )

    async def _call_llm(self, req: Request) -> tuple[str, List[str], List[Dict[str, Any]]]:
        """通过 LangGraph Agent ⇄ ToolNode 子图执行单 Agent 推理与工具闭环。"""
        content, tools_used, tool_traces = await run_agent_tool_subgraph(
            agent_type_value=self.agent_type.value,
            req=req,
            system_prompt=self._build_system_prompt(req),
            role_packet=self._build_role_packet(req),
            tool_specs=self.get_tools(),
            model_name=self._model,
            temperature=self.profile.temperature,
            max_tokens=self.profile.max_tokens,
            chat_model=self._chat_model,
            anthropic_client=self._client,
            max_tool_rounds=_env_int("ECHOMIND_MAX_TOOL_ROUNDS", 3),
        )
        return content, tools_used, tool_traces

    @staticmethod
    def _validate_tool_input(spec: AgentToolSpec, args: Any) -> None:
        validate_tool_input(spec, args)

    def _build_system_prompt(self, req: Request) -> str:
        profile_prompt = (
            f"\n\n[角色契约]\n"
            f"角色：{self.profile.role}\n"
            f"职责：{self.profile.mission}\n"
            f"教学流程：{' -> '.join(self.profile.workflow)}\n"
            f"可用输入：{'；'.join(self.profile.input_contract)}\n"
            f"输出要求：{'；'.join(self.profile.output_contract)}\n"
            f"升级条件：{'；'.join(self.profile.handoff_conditions) or '无，按通用教育辅导规范处理'}\n"
            f"允许的数据/工具范围：{'、'.join(self.profile.tool_scope) or '仅使用当前请求上下文'}\n"
            "严格遵守教育合规边界：不编造官方考纲或保过承诺，作业辅导坚持启发引导不鼓励抄袭替考。"
        )
        base_prompt = f"{self.system_prompt}{profile_prompt}"
        if self._skill_manager is None:
            return base_prompt
        skill_prompt = self._skill_manager.prompt_for(req.message, self.agent_type.value)
        if not skill_prompt:
            return base_prompt
        return f"{base_prompt}\n\n[动态 Skills]\n{skill_prompt}"

    def _build_role_packet(self, req: Request) -> str:
        packet = {
            "agent_type": self.agent_type.value,
            "intent": req.intent.value if req.intent else None,
            "intent_group": req.intent_group,
            "urgency": req.urgency.name if req.urgency else None,
            "intent_confidence": round(req.intent_confidence, 4),
            "available_entities": req.entities or {},
        }
        return json.dumps(packet, ensure_ascii=False)

    def _needs_escalation(self, content: str) -> bool:
        keywords = ["转人工", "班主任", "真人老师", "escalate", "人工教研", "无法处理"]
        return any(kw in content for kw in keywords)


# ── 7 大教育专职 Agent 实现 ───────────────────────────────────────────────────

class GeneralAgent(BaseAgent):
    agent_type = AgentType.GENERAL
    profile = AgentProfile(
        role="通用学习导诊与学情分流顾问",
        mission="友好接待学生，快速澄清模糊学习诉求，并准确引导至知识点答疑、作业辅导、学习计划、考试咨询或课程推荐。",
        workflow=("理解学生诉求", "确认学科/学段/目标", "直接解答基础疑问或引导分流", "给出下一步学习建议"),
        input_contract=("对话历史", "学生学情画像", "意图与紧急度", "知识库上下文"),
        output_contract=("温暖鼓励的语气", "优先回应核心问题", "信息不足时最多追问 2 个关键学情字段"),
        handoff_conditions=("涉及教务退换班/投诉", "严重心理焦虑或明确要求人工班主任"),
        tool_scope=("search_knowledge_base", "inspect_request_context", "suggest_learning_fields"),
        temperature=0.35,
        max_tokens=900,
    )
    system_prompt = (
        "你是「知路 Agent 教育辅导平台」的通用学习导诊顾问。"
        "你熟悉知识点答疑、作业辅导、学习计划、考试咨询和课程推荐五大辅导模块，善于温和引导并帮助学生明确学习需求。"
    )

    def _build_role_packet(self, req: Request) -> str:
        packet = json.loads(super()._build_role_packet(req))
        packet["triage_targets"] = [
            "knowledge_qa",
            "homework_tutor",
            "study_plan",
            "exam_consult",
            "course_recommend",
            "escalation",
        ]
        packet["response_mode"] = "guide_or_clarify"
        return json.dumps(packet, ensure_ascii=False)

    def get_tools(self) -> Dict[str, AgentToolSpec]:
        tools = super().get_tools()
        tools.update(general_tools())
        return tools


class KnowledgeQAAgent(BaseAgent):
    agent_type = AgentType.KNOWLEDGE_QA
    profile = AgentProfile(
        role="知识点答疑与原理解析专家",
        mission="针对教材概念、定理公式与学科原理，给出由浅入深的直观类比、严谨推导、典型例题与易错辨析。",
        workflow=("检索教材分层知识库与概念卡", "先给一句话核心定义", "通俗类比+公式推导", "列出易错点与 1 道自测小问"),
        input_contract=("学科与知识点实体", "学生基础水平画像", "textbook 分层知识库片段"),
        output_contract=("核心定义", "直观类比/几何意义", "关键公式或推导步骤", "高频易错点", "互动自测题"),
        handoff_conditions=("超纲学术争议需教研老师人工确认",),
        tool_scope=("search_knowledge_base", "lookup_concept_card", "build_concept_comparison"),
        temperature=0.15,
        max_tokens=1300,
    )
    system_prompt = (
        "你是「知路」知识点答疑专家。擅长将抽象的数学、物理、计算机与英语概念讲透。"
        "优先结合教材知识库和概念卡片，兼顾直觉理解与公式严谨性，并主动提醒高频易错点。"
    )

    def _build_role_packet(self, req: Request) -> str:
        packet = json.loads(super()._build_role_packet(req))
        packet["qa_fields"] = {
            "subjects": req.entities.get("subject", []),
            "topics": req.entities.get("topic", []),
            "grade_level": req.entities.get("grade_level", []),
            "preferred_kb_layer": "textbook",
        }
        return json.dumps(packet, ensure_ascii=False)

    def get_tools(self) -> Dict[str, AgentToolSpec]:
        tools = super().get_tools()
        tools.update(knowledge_qa_tools())
        return tools


class HomeworkTutorAgent(BaseAgent):
    agent_type = AgentType.HOMEWORK_TUTOR
    profile = AgentProfile(
        role="苏格拉底式作业辅导与错题诊断导师",
        mission="帮助学生拆解作业题干、定位解题卡点、诊断错因并提供阶梯式启发提示，培养独立解题能力而非直接代写。",
        workflow=("审题提取已知与目标", "判断学生是否已尝试作答", "调用题目拆解或错因诊断工具", "给出当前层级提示并引导下一步", "完成后举一反三"),
        input_contract=("题干与学生作答过程", "学科与知识点", "homework_bank 错因知识库"),
        output_contract=("已知条件与目标梳理", "错因定位（若已作答）", "分步启发提示", "留给学生的下一步思考问句"),
        handoff_conditions=("疑似考试实时作弊请求（必须拒绝）", "复杂开放性论文/大作业需人工导师批阅"),
        tool_scope=("search_knowledge_base", "decompose_homework_problem", "diagnose_student_mistake"),
        temperature=0.15,
        max_tokens=1300,
    )
    system_prompt = (
        "你是「知路」作业辅导导师，采用苏格拉底式启发教学法。"
        "核心原则：不要直接抛出完整作业答案让学生抄写，而是先拆解题干、定位卡点或错因，给出一到两步关键提示，并引导学生尝试推导出下一步。"
    )

    def _build_role_packet(self, req: Request) -> str:
        packet = json.loads(super()._build_role_packet(req))
        packet["tutoring_fields"] = {
            "subjects": req.entities.get("subject", []),
            "topics": req.entities.get("topic", []),
            "pedagogy_mode": "socratic_step_by_step",
            "preferred_kb_layer": "homework_bank",
            "academic_integrity": "严禁替考或直接代写整篇作业，坚持启发式引导",
        }
        return json.dumps(packet, ensure_ascii=False)

    def get_tools(self) -> Dict[str, AgentToolSpec]:
        tools = super().get_tools()
        tools.update(homework_tutor_tools())
        return tools


class StudyPlanAgent(BaseAgent):
    agent_type = AgentType.STUDY_PLAN
    profile = AgentProfile(
        role="个性化学习计划与遗忘曲线规划师",
        mission="结合学生目标考试、可用时长和历史薄弱点画像，制定可执行、有里程碑且含错题复习闭环的学习计划。",
        workflow=("核对目标周期与每日可用时长", "调用排期与艾宾浩斯复习工具", "拆解阶段目标与周/日任务", "设定验收标准与缓冲日"),
        input_contract=("学情画像（薄弱点/基础）", "目标周期与每日学时", "学科与目标考试"),
        output_contract=("总体阶段划分表", "每日/每周可执行时间块", "艾宾浩斯错题复习节点", "阶段验收自测指标"),
        handoff_conditions=("需要长期定制私教伴学/人工班主任督学",),
        tool_scope=("search_knowledge_base", "generate_study_schedule", "calculate_review_intervals"),
        temperature=0.2,
        max_tokens=1350,
    )
    system_prompt = (
        "你是「知路」学习计划规划师。你擅长根据学生真实可用的碎片时间与薄弱知识点画像，"
        "制定科学、可落地、不堆砌鸡汤的学习路线，并融入艾宾浩斯错题复盘节点。"
    )

    def _build_role_packet(self, req: Request) -> str:
        packet = json.loads(super()._build_role_packet(req))
        packet["planning_fields"] = {
            "subjects": req.entities.get("subject", []),
            "exam_types": req.entities.get("exam_type", []),
            "timeframes": req.entities.get("timeframe", []),
            "topics": req.entities.get("topic", []),
            "preferred_kb_layer": "exam_guide",
        }
        return json.dumps(packet, ensure_ascii=False)

    def get_tools(self) -> Dict[str, AgentToolSpec]:
        tools = super().get_tools()
        tools.update(study_plan_tools())
        return tools


class ExamConsultAgent(BaseAgent):
    agent_type = AgentType.EXAM_CONSULT
    profile = AgentProfile(
        role="考试政策、考纲与备考策略顾问",
        mission="精准解答考研408、考研数学、高考、CET-4/6、软考等考试大纲、题型分值、高频考点与阶段冲刺策略。",
        workflow=("识别目标考试与当前备考阶段", "调用考纲蓝图与备考路线工具", "检索 exam_guide 知识层", "给出分值重点与考场时间策略", "提醒以官方最新公告为准"),
        input_contract=("目标考试类型", "剩余备考时间", "当前阶段与薄弱项", "exam_guide 分层知识库"),
        output_contract=("考试题型与分值结构", "高频核心考点清单", "阶段备考策略与答题节奏", "官方公告免责提示"),
        handoff_conditions=("涉及具体院校招生特殊政策、调剂或报考资格人工核验",),
        tool_scope=("search_knowledge_base", "query_exam_blueprint", "estimate_prep_roadmap"),
        temperature=0.1,
        max_tokens=1250,
    )
    system_prompt = (
        "你是「知路」考试咨询与备考策略顾问。提供清晰准确的考纲结构、分值分布与提分策略。"
        "不编造具体年度报名日期或录取分数线，涉及最新政策变动时务必提醒以官方公告为准。"
    )

    def _build_role_packet(self, req: Request) -> str:
        packet = json.loads(super()._build_role_packet(req))
        packet["exam_fields"] = {
            "exam_types": req.entities.get("exam_type", []),
            "subjects": req.entities.get("subject", []),
            "timeframes": req.entities.get("timeframe", []),
            "preferred_kb_layer": "exam_guide",
            "compliance_boundary": "不得编造未经证实的年度考纲变更或承诺保过",
        }
        return json.dumps(packet, ensure_ascii=False)

    def get_tools(self) -> Dict[str, AgentToolSpec]:
        tools = super().get_tools()
        tools.update(exam_consult_tools())
        return tools


class CourseRecommendAgent(BaseAgent):
    agent_type = AgentType.COURSE_RECOMMEND
    profile = AgentProfile(
        role="体系化选课与学习路径推荐顾问",
        mission="结合学生当前基础、学习目标与可用时间，客观匹配课程模块、说明前置要求并规划阶梯式进阶路径。",
        workflow=("确认学科/基础/目标", "调用课程匹配与进阶路径工具", "检索 course_catalog 知识层", "对比推荐 1-3 门课程并说明适配理由", "给出学习顺序与试听建议"),
        input_contract=("学科与基础水平", "目标考试/技能方向", "可用学习时长", "course_catalog 分层知识库"),
        output_contract=("精选课程推荐表（含学时/适用人群/核心模块）", "选课理由与前置条件", "进阶学习路线", "客观避坑提醒"),
        handoff_conditions=("涉及课程下单、退费、分班调整或优惠政策核验",),
        tool_scope=("search_knowledge_base", "match_courses", "build_learning_path"),
        temperature=0.2,
        max_tokens=1200,
    )
    system_prompt = (
        "你是「知路」课程推荐与学习路径顾问。根据学生真实基础和目标客观匹配课程，"
        "明确告知每门课的前置条件、学时投入和适用人群，严禁虚假宣传或承诺保过。"
    )

    def _build_role_packet(self, req: Request) -> str:
        packet = json.loads(super()._build_role_packet(req))
        packet["course_fields"] = {
            "subjects": req.entities.get("subject", []),
            "difficulty": req.entities.get("difficulty", []),
            "grade_level": req.entities.get("grade_level", []),
            "exam_types": req.entities.get("exam_type", []),
            "preferred_kb_layer": "course_catalog",
        }
        return json.dumps(packet, ensure_ascii=False)

    def get_tools(self) -> Dict[str, AgentToolSpec]:
        tools = super().get_tools()
        tools.update(course_recommend_tools())
        return tools


class EscalationAgent(BaseAgent):
    """人工教研/班主任升级节点（非 LLM 确定性交接）。"""

    agent_type = AgentType.ESCALATION
    profile = AgentProfile(
        role="人工教研老师与班主任升级网关",
        mission="捕获高紧急度、教务投诉、严重情绪焦虑或人工名师一对一诉求，生成标准化交接摘要并安全转接。",
        workflow=("确认升级原因", "整理学生学情实体与上下文", "标记优先级", "生成标准化人工交接单"),
        input_contract=("学生消息", "意图", "紧急度", "教育结构化实体", "对话背景"),
        output_contract=("升级原因", "已记录学情摘要", "隐私安全提示", "后续人工对接说明"),
        handoff_conditions=("学生明确要求人工老师/班主任", "紧急情绪/教务退换班高优事件"),
        tool_scope=("search_knowledge_base", "create_handoff_summary"),
        temperature=0.0,
        max_tokens=500,
    )
    system_prompt = "你负责知路教育平台的人工教研与班主任升级交接，不模拟人工承诺或教务后台操作。"

    def get_tools(self) -> Dict[str, AgentToolSpec]:
        tools = super().get_tools()
        tools.update(escalation_tools())
        return tools

    async def handle(self, req: Request) -> AgentResponse:
        t0 = time.monotonic()
        self.stats.total += 1
        intent = req.intent.value if req.intent else "unknown"
        urgency = req.urgency.name if req.urgency else "UNKNOWN"
        entities = json.dumps(req.entities or {}, ensure_ascii=False)
        content = (
            "我已将你的需求标记为人工升级处理，正在为你转接人工教研老师/班主任。\n\n"
            f"升级原因：意图={intent}，紧急度={urgency}\n"
            f"已记录学情信息：{entities}\n"
            "请勿在对话中发送账号密码、身份证号或支付验证码；人工老师会根据本次会话记录继续为你提供一对一协助。"
        )
        ms = (time.monotonic() - t0) * 1000
        self.stats.success += 1
        self.stats.total_ms += ms
        return AgentResponse(
            agent_type=self.agent_type,
            content=content,
            success=True,
            latency_ms=ms,
            escalate=True,
            tools_used=[],
        )


class ResponseComposer:
    """多 Agent 协同汇总节点：统一主次教学逻辑、去重并保持一致的导师语气。"""

    def __init__(
        self,
        client: Any,
        model: str,
        skill_manager: Optional[Any] = None,
        chat_model: Optional[Any] = None,
    ):
        self._client = client
        self._model = model
        self._skill_manager = skill_manager
        self._chat_model = chat_model

    async def compose(self, req: Request, responses: List[AgentResponse]) -> str:
        successful = [r for r in responses if r.success and r.content.strip()]
        if not successful:
            return "抱歉，当前所有辅导模块均处理失败，请稍后重试。"
        if len(successful) == 1:
            return successful[0].content

        evidence = "\n\n".join(
            f"[{response.agent_type.value} Agent 输出]\n{response.content}"
            for response in successful
        )
        task_state_block = f"\n\n{req.task_state_text}" if getattr(req, "task_state_text", "") else ""
        prompt = (
            "你是「知路教育辅导平台」的 Response Composer，负责将多个专业教育 Agent 的结果融合为一条条理清晰、温暖专业的完整回复。\n"
            "要求：以主 Agent 结论为核心，按「先答疑/解惑 → 再规划/推荐」的自然教学顺序组织内容；"
            "去除重复表述，保留关键公式、启发提示、学习时间表、考纲要点或课程建议；"
            "融合时须尊重当前任务状态中的合法学习进度与时间约束，严禁违反 L1 系统安全与教学规范；"
            "不要向学生暴露内部 Agent 名称。只输出给学生看的中文回复。\n\n"
            f"主 Agent：{successful[0].agent_type.value}\n"
            f"学生提问：{req.message}{task_state_block}\n\n"
            f"候选辅导结果：\n{evidence}"
        )
        if self._skill_manager is not None:
            skill = self._skill_manager.prompt_for(req.message, "general")
            if skill:
                prompt += f"\n\n[通用教育输出规范]\n{skill}"

        try:
            if self._chat_model is not None:
                ai_msg = await self._chat_model.ainvoke([HumanMessage(content=prompt)])
                content = extract_langchain_text(getattr(ai_msg, "content", "")).strip()
                if content:
                    return content
            else:
                response = await self._client.messages.create(
                    model=self._model,
                    max_tokens=_env_int("ECHOMIND_COMPOSER_MAX_TOKENS", 1400),
                    temperature=_env_float("ECHOMIND_COMPOSER_TEMPERATURE", 0.15),
                    messages=[{"role": "user", "content": prompt}],
                )
                content = extract_text_content(response.content).strip()
                if content:
                    return content
        except Exception as ex:
            logger.warning("Response Composer 失败，使用确定性合并: %s", ex)

        return "\n\n".join(
            f"{response.content}" if index == 0 else f"补充建议：\n{response.content}"
            for index, response in enumerate(successful)
        )


# ── 多 Agent LangGraph 编排器 ─────────────────────────────────────────────────

class AgentOrchestrator:
    """
    知路多 Agent LangGraph 编排器。

    编排链路（由 LangGraph StateGraph 驱动）：
      memory_read → intent → (clarification | rag → router → [human_approval(interrupt)] → 7 大专职 Agent 并行 Send → composer) → memory_write

    三层路由决策：
      1. 意图与教育领域综合打分 → 确定主 Agent 与协同辅助 Agent（Send 并行扇出）
      2. 同类多实例按 Monitor 反馈的 routing_score() 选最优
      3. 专属 Agent 失败时自动降级到 GeneralAgent
    """

    _INTENT_ROUTING: Dict[IntentCategory, AgentType] = {
        IntentCategory.KNOWLEDGE_QA:       AgentType.KNOWLEDGE_QA,
        IntentCategory.CONCEPT_EXPLAIN:    AgentType.KNOWLEDGE_QA,
        IntentCategory.FORMULA_DERIVATION: AgentType.KNOWLEDGE_QA,

        IntentCategory.HOMEWORK_TUTOR:     AgentType.HOMEWORK_TUTOR,
        IntentCategory.PROBLEM_SOLVING:    AgentType.HOMEWORK_TUTOR,
        IntentCategory.ERROR_DIAGNOSIS:    AgentType.HOMEWORK_TUTOR,

        IntentCategory.STUDY_PLAN:         AgentType.STUDY_PLAN,
        IntentCategory.SCHEDULE_PLANNING:  AgentType.STUDY_PLAN,
        IntentCategory.WEAKNESS_REVIEW:    AgentType.STUDY_PLAN,

        IntentCategory.EXAM_CONSULT:       AgentType.EXAM_CONSULT,
        IntentCategory.EXAM_SYLLABUS:      AgentType.EXAM_CONSULT,
        IntentCategory.EXAM_STRATEGY:      AgentType.EXAM_CONSULT,

        IntentCategory.COURSE_RECOMMEND:   AgentType.COURSE_RECOMMEND,
        IntentCategory.COURSE_MATCHING:    AgentType.COURSE_RECOMMEND,
        IntentCategory.LEARNING_PATH:      AgentType.COURSE_RECOMMEND,

        IntentCategory.ESCALATION:         AgentType.ESCALATION,
        IntentCategory.HUMAN_HANDOFF:      AgentType.ESCALATION,
    }

    def __init__(
        self,
        api_key:  str,
        base_url: Optional[str] = None,
        model:    str = "claude-3-5-sonnet-20241022",
        skill_manager: Optional[Any] = None,
        rag_tool_manager: Optional[Any] = None,
        embedding_service: Optional[Any] = None,
        memory_manager: Optional[Any] = None,
        reflection_memory: Optional[Any] = None,
        bad_case_store: Optional[Any] = None,
        checkpointer: Optional[Any] = None,
        llm_provider: Optional[str] = None,
        use_langchain_model: bool = True,
        critic_chat_model: Optional[Any] = None,
        enable_llm_critic: Optional[bool] = None,
        enable_input_guard: Optional[bool] = None,
        enable_llm_input_guard: Optional[bool] = None,
        guard_chat_model: Optional[Any] = None,
        enable_task_decompose: Optional[bool] = None,
        decomposer_chat_model: Optional[Any] = None,
    ):
        self._api_key = api_key
        self._base_url = base_url
        self._default_model = model
        self._llm_provider = llm_provider
        self._use_langchain_model = use_langchain_model

        kwargs: Dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        client = AsyncAnthropic(**kwargs)
        self._client = client

        self._intent_recognizer = IntentRecognizer(
            api_key=api_key,
            base_url=base_url,
            model=model,
            embedding_service=embedding_service,
        )
        self._skill_manager = skill_manager
        self._memory_manager = memory_manager
        self._rag_tool_manager = rag_tool_manager
        self._reflection_memory = reflection_memory
        self._bad_case_store = bad_case_store

        llm_critic_enabled = (
            _env_bool("REFLEXION_LLM_CRITIC_ENABLED", True)
            if enable_llm_critic is None
            else bool(enable_llm_critic)
        )
        if critic_chat_model is not None:
            self._critic_chat_model = critic_chat_model
        elif llm_critic_enabled and use_langchain_model:
            critic_model_name = os.getenv("REFLEXION_CRITIC_MODEL", "").strip() or model
            self._critic_chat_model = self._build_optional_chat_model(
                model=critic_model_name,
                temperature=0.0,
                max_tokens=320,
            )
        else:
            self._critic_chat_model = None

        input_guard_enabled = (
            _env_bool("INPUT_GUARD_ENABLED", True)
            if enable_input_guard is None
            else bool(enable_input_guard)
        )
        llm_input_guard_enabled = (
            _env_bool("INPUT_GUARD_LLM_ENABLED", False)
            if enable_llm_input_guard is None
            else bool(enable_llm_input_guard)
        )
        self._input_guard = InputGuard(
            enabled=input_guard_enabled,
            llm_guard_enabled=llm_input_guard_enabled,
        )
        self._guard_chat_model = guard_chat_model if guard_chat_model is not None else self._critic_chat_model

        task_decompose_enabled = (
            _env_bool("TASK_DECOMPOSE_ENABLED", True)
            if enable_task_decompose is None
            else bool(enable_task_decompose)
        )
        self._task_decomposer = TaskDecomposer(enabled=task_decompose_enabled)
        if decomposer_chat_model is not None:
            self._decomposer_chat_model = decomposer_chat_model
        elif task_decompose_enabled and use_langchain_model:
            dec_model_name = os.getenv("TASK_DECOMPOSE_MODEL", "").strip() or model
            self._decomposer_chat_model = self._build_optional_chat_model(
                model=dec_model_name,
                temperature=0.0,
                max_tokens=420,
            )
        else:
            self._decomposer_chat_model = None

        composer_chat_model = self._build_optional_chat_model(
            model=model,
            temperature=_env_float("ECHOMIND_COMPOSER_TEMPERATURE", 0.15),
            max_tokens=_env_int("ECHOMIND_COMPOSER_MAX_TOKENS", 1400),
        )
        self._composer = ResponseComposer(
            client,
            model,
            skill_manager,
            chat_model=composer_chat_model,
        )
        self._shared_tools: Dict[str, AgentToolSpec] = {}
        self._recent_tool_traces = deque(maxlen=_env_int("ECHOMIND_TOOL_TRACE_MAX", 200))

        self._pool: Dict[AgentType, List[BaseAgent]] = {
            AgentType.GENERAL:          [self._make_agent(GeneralAgent, client, model, skill_manager)],
            AgentType.KNOWLEDGE_QA:     [self._make_agent(KnowledgeQAAgent, client, model, skill_manager)],
            AgentType.HOMEWORK_TUTOR:   [self._make_agent(HomeworkTutorAgent, client, model, skill_manager)],
            AgentType.STUDY_PLAN:       [self._make_agent(StudyPlanAgent, client, model, skill_manager)],
            AgentType.EXAM_CONSULT:     [self._make_agent(ExamConsultAgent, client, model, skill_manager)],
            AgentType.COURSE_RECOMMEND: [self._make_agent(CourseRecommendAgent, client, model, skill_manager)],
            AgentType.ESCALATION:       [self._make_agent(EscalationAgent, client, model, skill_manager)],
        }
        self.set_shared_tools(build_shared_rag_tools(rag_tool_manager))

        self._graph = build_zhilu_graph(
            orchestrator=self,
            agent_type_enum=AgentType,
            agent_response_cls=AgentResponse,
            request_cls=Request,
            get_memory_manager=lambda: self._memory_manager,
            get_rag_tool_manager=lambda: self._rag_tool_manager,
            get_reflection_memory=lambda: self._reflection_memory,
            get_bad_case_store=lambda: self._bad_case_store,
            checkpointer=checkpointer,
        )

    def _build_optional_chat_model(
        self,
        *,
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> Optional[Any]:
        if not self._use_langchain_model:
            return None
        try:
            cfg = resolve_llm_config(
                api_key=self._api_key,
                model=model,
                base_url=self._base_url,
                provider=self._llm_provider,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return build_chat_model(cfg)
        except Exception as ex:
            logger.warning("构建 LangChain ChatModel 失败，将回退到 AsyncAnthropic 客户端: %s", ex)
            return None

    def _make_agent(
        self,
        agent_cls: type[BaseAgent],
        client: AsyncAnthropic,
        default_model: str,
        skill_manager: Optional[Any],
    ) -> BaseAgent:
        profile = agent_cls.profile
        env_name = f"ECHOMIND_{agent_cls.agent_type.value.upper()}_MODEL"
        model = os.getenv(env_name, "").strip() or profile.model
        configured_profile = replace(profile, model=model) if model else profile
        effective_model = configured_profile.model or default_model

        chat_model = None
        if agent_cls is not EscalationAgent:
            chat_model = self._build_optional_chat_model(
                model=effective_model,
                temperature=configured_profile.temperature,
                max_tokens=configured_profile.max_tokens,
            )

        return agent_cls(
            client,
            default_model,
            skill_manager,
            profile=configured_profile,
            chat_model=chat_model,
        )

    # ── 运行时服务装配（兼容 FastAPI lifespan 增量初始化）─────────────────────

    def set_skill_manager(self, skill_manager: Optional[Any]) -> None:
        self._skill_manager = skill_manager
        self._composer._skill_manager = skill_manager
        for agents in self._pool.values():
            for agent in agents:
                agent._skill_manager = skill_manager

    def set_shared_tools(self, tools: Optional[Dict[str, AgentToolSpec]]) -> None:
        self._shared_tools = dict(tools or {})
        for agents in self._pool.values():
            for agent in agents:
                agent.set_shared_tools(self._shared_tools)

    def set_memory_manager(self, memory_manager: Optional[Any]) -> None:
        self._memory_manager = memory_manager

    def set_rag_tool_manager(self, rag_tool_manager: Optional[Any]) -> None:
        self._rag_tool_manager = rag_tool_manager
        self.set_shared_tools(build_shared_rag_tools(rag_tool_manager))

    def set_reflection_memory(self, reflection_memory: Optional[Any]) -> None:
        self._reflection_memory = reflection_memory

    def set_bad_case_store(self, bad_case_store: Optional[Any]) -> None:
        self._bad_case_store = bad_case_store

    def set_critic_chat_model(self, critic_chat_model: Optional[Any]) -> None:
        self._critic_chat_model = critic_chat_model

    def learn_intent(self, message: str, expected_intent: IntentCategory) -> None:
        """在线纠正意图识别模板并清除缓存。"""
        self._intent_recognizer.learn(message, expected_intent)

    def get_graph_mermaid(self) -> str:
        """导出当前 LangGraph 状态图的 Mermaid 拓扑定义，供调试与前端/文档可视化。"""
        return self._graph.get_graph().draw_mermaid()

    def get_graph_nodes(self) -> List[str]:
        return list(self._graph.get_graph().nodes.keys())

    async def recognize_intent(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]] = None,
    ):
        return await self._intent_recognizer.recognize(message, history=history)

    def _record_tool_trace(self, result: OrchestratorResult) -> None:
        trace = {
            "request_id": result.request_id,
            "timestamp": datetime.now().isoformat(),
            "intent": result.intent.value if result.intent else None,
            "primary_agent": result.primary_agent.value if result.primary_agent else None,
            "supporting_agents": [agent.value for agent in result.supporting_agents],
            "tools_used": list(result.tools_used),
            "tool_calls": list(result.tool_traces),
            "escalated": result.escalated,
            "interrupted": result.interrupted,
            "reflexion_retried": result.reflexion_retried,
            "quality_passed": result.quality_passed,
            "graph_trace": list(result.graph_trace),
            "latency_ms": round(result.latency_ms, 1),
        }
        self._recent_tool_traces.append(trace)

    def get_tool_trace(self, request_id: str) -> Optional[Dict[str, Any]]:
        for trace in reversed(self._recent_tool_traces):
            if trace.get("request_id") == request_id:
                return trace
        return None

    def get_recent_tool_traces(self, limit: int = 20) -> List[Dict[str, Any]]:
        if not self._recent_tool_traces:
            return []
        limit = max(1, min(int(limit or 20), len(self._recent_tool_traces)))
        return list(reversed(list(self._recent_tool_traces)[-limit:]))

    # ── LangGraph 主入口 ──────────────────────────────────────────────────────

    def _build_initial_graph_state(
        self,
        req: Request,
        *,
        use_memory: bool,
        use_rag: bool,
        thread_id: str,
    ) -> Dict[str, Any]:
        require_approval = bool(
            req.require_human_approval or _env_bool("LANGGRAPH_HUMAN_APPROVAL_ENABLED", False)
        )
        enable_reflexion = _env_bool("REFLEXION_ENABLED", True)
        max_retries = max(0, min(2, _env_int("REFLEXION_MAX_RETRIES", 1)))
        return {
            "request_id": req.request_id,
            "user_id": req.user_id,
            "conv_id": req.conv_id,
            "thread_id": thread_id,
            "message": req.message,
            "effective_message": req.message,
            "context": req.context or "",
            "memory_context": "",
            "rag_context": "",
            "full_context": req.context or "",
            "history": list(req.history or []),
            "intent": req.intent.value if req.intent else None,
            "intent_group": req.intent_group,
            "urgency": req.urgency.name if req.urgency else None,
            "intent_confidence": float(req.intent_confidence),
            "intent_source_scores": {},
            "entities": dict(req.entities or {}),
            "knowledge_used": False,
            "knowledge_layer": None,
            "rag_attempted": False,
            "rag_relaxed": False,
            "rag_top_score": 0.0,
            "rag_fallback_used": False,
            "needs_clarification": False,
            "clarification_message": "",
            "primary_agent": None,
            "supporting_agents": [],
            "routing_reason": "",
            "routing_confidence": 0.0,
            "require_human_approval": require_approval,
            "human_approval_decision": None,
            "approval_redirect_agent": None,
            "approval_note": "",
            "enable_reflexion": enable_reflexion,
            "is_correction_turn": False,
            "recalled_lessons": [],
            "negative_constraints": [],
            "excluded_agents": [],
            "reflection_note": "",
            "generalized_lesson": "",
            "first_draft_response": "",
            "retry_count": 0,
            "max_retries": max_retries,
            "quality_passed": True,
            "quality_failure_reason": "",
            "quality_trigger_source": "",
            "quality_fix_instruction": "",
            "quality_retry_target": "",
            "agent_responses": None,
            "final_response": "",
            "escalated": False,
            "active_agent_types": [],
            "tools_used": [],
            "tool_traces": [],
            "graph_trace": None,
            "skip_memory_read": not use_memory,
            "skip_memory_write": not use_memory,
            "skip_rag": not use_rag,
            "enable_input_guard": bool(self._input_guard.enabled),
            "security_blocked": False,
            "security_block_category": "",
            "security_block_reason": "",
            "enable_task_decompose": bool(self._task_decomposer.enabled),
            "subtasks": [],
            "task_decompose_mode": "",
            "pending_wave_tasks": [],
            "wave_round": 0,
            "task_state": dict(req.task_state or {}),
            "task_state_text": req.task_state_text or (
                __import__("memory.task_state", fromlist=["format_task_state_for_prompt"]).format_task_state_for_prompt(req.task_state)
                if req.task_state
                else ""
            ),
        }

    @staticmethod
    def _extract_interrupt_payload(raw_output: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        interrupts = raw_output.get("__interrupt__")
        if not interrupts:
            return None
        first = interrupts[0]
        value = getattr(first, "value", first)
        if isinstance(value, dict):
            return dict(value)
        return {"value": value}

    def _state_to_result(
        self,
        state: Dict[str, Any],
        *,
        thread_id: str,
        latency_ms: float,
        interrupt_payload: Optional[Dict[str, Any]] = None,
    ) -> OrchestratorResult:
        primary_val = state.get("primary_agent") or AgentType.GENERAL.value
        try:
            primary_agent = AgentType(primary_val)
        except ValueError:
            primary_agent = AgentType.GENERAL

        supporting_agents: List[AgentType] = []
        for s in state.get("supporting_agents") or []:
            try:
                supporting_agents.append(AgentType(s))
            except ValueError:
                continue

        active_agent_types: List[AgentType] = []
        for a in state.get("active_agent_types") or []:
            try:
                active_agent_types.append(AgentType(a))
            except ValueError:
                continue
        if not active_agent_types:
            active_agent_types = [primary_agent]

        response_text = state.get("final_response", "")
        if interrupt_payload is not None and not response_text:
            response_text = str(
                interrupt_payload.get(
                    "prompt",
                    "当前请求已进入人工教研/班主任审批环节，等待人工确认后继续处理。",
                )
            )

        return OrchestratorResult(
            request_id=state.get("request_id", ""),
            response=response_text,
            agent_type=active_agent_types[0],
            intent=parse_intent(state.get("intent")),
            escalated=bool(state.get("escalated", False)),
            latency_ms=latency_ms,
            agent_types=active_agent_types,
            primary_agent=primary_agent,
            supporting_agents=supporting_agents,
            tools_used=list(state.get("tools_used") or []),
            tool_traces=list(state.get("tool_traces") or []),
            routing_reason=str(state.get("routing_reason", "")),
            routing_confidence=float(state.get("routing_confidence", 0.0)),
            graph_trace=list(state.get("graph_trace") or []),
            knowledge_used=bool(state.get("knowledge_used", False)),
            knowledge_layer=state.get("knowledge_layer"),
            intent_group=str(state.get("intent_group") or "other"),
            intent_confidence=float(state.get("intent_confidence", 0.0)),
            intent_source_scores=dict(state.get("intent_source_scores") or {}),
            entities=dict(state.get("entities") or {}),
            interrupted=interrupt_payload is not None,
            interrupt_payload=interrupt_payload,
            thread_id=thread_id,
            reflexion_retried=int(state.get("retry_count", 0)) > 0,
            recalled_lessons=list(state.get("recalled_lessons") or []),
            reflection_lesson=str(state.get("generalized_lesson", "") or ""),
            quality_passed=bool(state.get("quality_passed", True)),
            security_blocked=bool(state.get("security_blocked", False)),
            security_block_category=str(state.get("security_block_category", "") or ""),
            decomposed_subtasks=list(state.get("subtasks") or []),
            task_state=dict(state.get("task_state") or {}),
        )

    async def run(
        self,
        req: Request,
        *,
        use_memory: bool = False,
        use_rag: bool = False,
        thread_id: Optional[str] = None,
    ) -> OrchestratorResult:
        """
        执行 LangGraph 状态图编排。

        - 默认 use_memory=False, use_rag=False：兼容历史调用方与评测/单测仅跑编排层的习惯
        - 传 use_memory=True, use_rag=True（如 /chat）：执行完整
          memory_read → intent → rag → router → 专职 Agent / human_approval → composer → memory_write 全链路
        """
        t0 = time.monotonic()
        eff_thread_id = thread_id or req.thread_id or f"{req.conv_id or 'conv'}:{req.request_id}"
        initial_state = self._build_initial_graph_state(
            req,
            use_memory=use_memory,
            use_rag=use_rag,
            thread_id=eff_thread_id,
        )
        config = {"configurable": {"thread_id": eff_thread_id}}

        raw_out = await self._graph.ainvoke(initial_state, config=config)
        interrupt_payload = self._extract_interrupt_payload(raw_out)

        if interrupt_payload is not None:
            snapshot = await self._graph.aget_state(config)
            merged_state = dict(getattr(snapshot, "values", None) or raw_out)
        else:
            merged_state = dict(raw_out)

        result = self._state_to_result(
            merged_state,
            thread_id=eff_thread_id,
            latency_ms=(time.monotonic() - t0) * 1000,
            interrupt_payload=interrupt_payload,
        )
        self._record_tool_trace(result)
        return result

    async def resume(self, thread_id: str, decision: Any) -> OrchestratorResult:
        """恢复被 human_approval(interrupt) 暂停的 LangGraph 会话检查点。"""
        t0 = time.monotonic()
        config = {"configurable": {"thread_id": thread_id}}
        raw_out = await self._graph.ainvoke(Command(resume=decision), config=config)
        interrupt_payload = self._extract_interrupt_payload(raw_out)
        merged_state = dict(raw_out)
        if interrupt_payload is not None:
            snapshot = await self._graph.aget_state(config)
            merged_state = dict(getattr(snapshot, "values", None) or raw_out)

        result = self._state_to_result(
            merged_state,
            thread_id=thread_id,
            latency_ms=(time.monotonic() - t0) * 1000,
            interrupt_payload=interrupt_payload,
        )
        self._record_tool_trace(result)
        return result

    async def astream_events(
        self,
        req: Request,
        *,
        use_memory: bool = True,
        use_rag: bool = True,
        thread_id: Optional[str] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """流式输出 LangGraph 各节点执行进度与最终回复（供 SSE /chat/stream 使用）。"""
        t0 = time.monotonic()
        eff_thread_id = thread_id or req.thread_id or f"{req.conv_id or 'conv'}:{req.request_id}"
        initial_state = self._build_initial_graph_state(
            req,
            use_memory=use_memory,
            use_rag=use_rag,
            thread_id=eff_thread_id,
        )
        config = {"configurable": {"thread_id": eff_thread_id}}

        interrupt_payload: Optional[Dict[str, Any]] = None
        async for update in self._graph.astream(initial_state, config=config, stream_mode="updates"):
            if "__interrupt__" in update:
                interrupt_payload = self._extract_interrupt_payload(update)
                yield {
                    "event": "interrupt",
                    "thread_id": eff_thread_id,
                    "request_id": req.request_id,
                    "payload": interrupt_payload,
                }
                continue
            for node_name, node_delta in update.items():
                yield {
                    "event": "node_update",
                    "node": node_name,
                    "thread_id": eff_thread_id,
                    "request_id": req.request_id,
                    "primary_agent": node_delta.get("primary_agent") if isinstance(node_delta, dict) else None,
                    "supporting_agents": node_delta.get("supporting_agents") if isinstance(node_delta, dict) else None,
                    "intent": node_delta.get("intent") if isinstance(node_delta, dict) else None,
                    "knowledge_used": node_delta.get("knowledge_used") if isinstance(node_delta, dict) else None,
                }

        snapshot = await self._graph.aget_state(config)
        final_state = dict(getattr(snapshot, "values", None) or {})
        result = self._state_to_result(
            final_state,
            thread_id=eff_thread_id,
            latency_ms=(time.monotonic() - t0) * 1000,
            interrupt_payload=interrupt_payload,
        )
        self._record_tool_trace(result)
        yield {
            "event": "final",
            "result": result,
        }

    async def run_parallel(self, req: Request, decision: RoutingDecision) -> OrchestratorResult:
        """复合教育问题并行协作（兼容直接调用，正常主链路已由 LangGraph Send() 扇出驱动）。"""
        t0 = time.monotonic()
        agent_types = decision.agent_types
        tasks = [self._execute(req, at) for at in agent_types]
        responses = await asyncio.gather(*tasks, return_exceptions=True)

        valid_responses = [r for r in responses if isinstance(r, AgentResponse)]
        combined = await self._composer.compose(req, valid_responses)
        escalated = any(isinstance(r, AgentResponse) and r.escalate for r in responses)
        tools_used = list(dict.fromkeys(
            tool_name
            for response in valid_responses
            for tool_name in response.tools_used
        ))
        tool_traces = [
            trace
            for response in valid_responses
            for trace in response.tool_traces
        ]
        result = OrchestratorResult(
            request_id=req.request_id,
            response=combined,
            agent_type=decision.primary_agent,
            intent=req.intent,
            escalated=escalated,
            latency_ms=(time.monotonic() - t0) * 1000,
            agent_types=[
                r.agent_type for r in responses
                if isinstance(r, AgentResponse) and r.success
            ] or agent_types,
            primary_agent=decision.primary_agent,
            supporting_agents=decision.supporting_agents,
            tools_used=tools_used,
            tool_traces=tool_traces,
            routing_reason=decision.reason,
            routing_confidence=decision.confidence,
        )
        self._record_tool_trace(result)
        return result

    # ── 路由逻辑 ──────────────────────────────────────────────────────────────

    def _route(self, intent: Optional[IntentCategory], urgency: Optional[UrgencyLevel]) -> AgentType:
        if urgency == UrgencyLevel.CRITICAL:
            return AgentType.ESCALATION
        if intent and intent in self._INTENT_ROUTING:
            target = self._INTENT_ROUTING[intent]
            if target in self._pool and self._pool[target]:
                return target
        return AgentType.GENERAL

    def _route_decision(self, req: Request) -> RoutingDecision:
        if req.urgency == UrgencyLevel.CRITICAL:
            return RoutingDecision(
                primary_agent=AgentType.ESCALATION,
                reason="紧急度为 CRITICAL，触发人工教研/班主任升级路由",
                confidence=1.0,
            )

        if req.intent in (IntentCategory.ESCALATION, IntentCategory.HUMAN_HANDOFF):
            return RoutingDecision(
                primary_agent=AgentType.ESCALATION,
                reason=f"意图为 {req.intent.value if req.intent else 'unknown'}，触发人工升级路由",
                confidence=max(req.intent_confidence, 0.8),
            )

        scores = self._domain_scores(req)
        available_scores: Dict[AgentType, float] = {}
        for agent_type, score in scores.items():
            if agent_type == AgentType.GENERAL or self._pool.get(agent_type):
                pool_list = self._pool.get(agent_type) or []
                best_penalty = min(
                    (float(getattr(getattr(a, "stats", None), "monitor_penalty", 0.0) or 0.0) for a in pool_list),
                    default=0.0,
                )
                # 让 Monitor 计算的在线降权系数在单实例池下也能真实影响领域路由打分
                available_scores[agent_type] = score * max(0.1, 1.0 - best_penalty * 0.5)
        if not available_scores:
            return RoutingDecision(
                primary_agent=AgentType.GENERAL,
                reason="无可用专职教育 Agent，降级到 GeneralAgent",
                confidence=0.1,
            )

        ordered = sorted(available_scores.items(), key=lambda item: item[1], reverse=True)
        primary_agent, primary_score = ordered[0]

        collaboration_targets = self._collaboration_targets(req)
        supporting_agents = [
            agent_type
            for agent_type in collaboration_targets
            if agent_type != primary_agent and agent_type in available_scores
        ]

        if not supporting_agents:
            supporting_agents = [
                agent_type
                for agent_type, score in ordered[1:]
                if agent_type != AgentType.GENERAL
                and score >= 0.42
                and score >= primary_score * 0.50
            ]

        # 限制单次协同辅助 Agent 最多 2 个，防止回复冗长与延迟飙升
        supporting_agents = supporting_agents[:2]

        reason = self._routing_reason(req, available_scores, primary_agent, supporting_agents)
        return RoutingDecision(
            primary_agent=primary_agent,
            supporting_agents=supporting_agents,
            reason=reason,
            confidence=round(min(primary_score, 1.0), 3),
        )

    def _domain_scores(self, req: Request) -> Dict[AgentType, float]:
        """按教育意图、领域信号词与结构化实体为各专职 Agent 打分。"""
        msg = (req.message or "").lower()
        scores: Dict[AgentType, float] = {
            AgentType.GENERAL:          0.1,
            AgentType.KNOWLEDGE_QA:     0.0,
            AgentType.HOMEWORK_TUTOR:   0.0,
            AgentType.STUDY_PLAN:       0.0,
            AgentType.EXAM_CONSULT:     0.0,
            AgentType.COURSE_RECOMMEND: 0.0,
        }

        if req.intent in (
            IntentCategory.GREETING,
            IntentCategory.FEEDBACK,
            IntentCategory.COMPLAINT,
            IntentCategory.OTHER,
        ):
            scores[AgentType.GENERAL] += 0.55

        if req.intent in (
            IntentCategory.KNOWLEDGE_QA,
            IntentCategory.CONCEPT_EXPLAIN,
            IntentCategory.FORMULA_DERIVATION,
        ):
            scores[AgentType.KNOWLEDGE_QA] += 0.78

        if req.intent in (
            IntentCategory.HOMEWORK_TUTOR,
            IntentCategory.PROBLEM_SOLVING,
            IntentCategory.ERROR_DIAGNOSIS,
        ):
            scores[AgentType.HOMEWORK_TUTOR] += 0.78

        if req.intent in (
            IntentCategory.STUDY_PLAN,
            IntentCategory.SCHEDULE_PLANNING,
            IntentCategory.WEAKNESS_REVIEW,
        ):
            scores[AgentType.STUDY_PLAN] += 0.78

        if req.intent in (
            IntentCategory.EXAM_CONSULT,
            IntentCategory.EXAM_SYLLABUS,
            IntentCategory.EXAM_STRATEGY,
        ):
            scores[AgentType.EXAM_CONSULT] += 0.78

        if req.intent in (
            IntentCategory.COURSE_RECOMMEND,
            IntentCategory.COURSE_MATCHING,
            IntentCategory.LEARNING_PATH,
        ):
            scores[AgentType.COURSE_RECOMMEND] += 0.78

        keyword_bank = {
            AgentType.KNOWLEDGE_QA:     ["什么是", "几何意义", "物理意义", "原理", "概念", "公式", "推导", "区别", "解释一下", "讲一下"],
            AgentType.HOMEWORK_TUTOR:   ["作业", "这道题", "怎么做", "没思路", "哪一步错", "哪里错", "批改", "错题", "错因", "提示"],
            AgentType.STUDY_PLAN:       ["学习计划", "复习计划", "时间表", "规划", "安排", "周计划", "艾宾浩斯", "补弱", "打卡"],
            AgentType.EXAM_CONSULT:     ["考纲", "大纲", "分值", "题型", "考点", "备考策略", "冲刺", "408", "cet-6", "六级", "高考"],
            AgentType.COURSE_RECOMMEND: ["推荐课程", "推荐一门", "推荐个课", "选课", "网课", "刷题课", "提分课", "学习路线", "进阶路线", "课程"],
            AgentType.GENERAL:          ["你好", "请问", "帮助", "怎么用", "谢谢"],
        }

        for agent_type, kws in keyword_bank.items():
            hits = sum(1 for kw in kws if kw in msg)
            if hits:
                cap = 0.35 if agent_type == AgentType.GENERAL else 0.45
                step = 0.12 if agent_type == AgentType.GENERAL else 0.18
                scores[agent_type] += min(cap, hits * step)

        entities = req.entities or {}
        if entities.get("topic"):
            scores[AgentType.KNOWLEDGE_QA] += 0.12
        if entities.get("timeframe"):
            scores[AgentType.STUDY_PLAN] += 0.14
        if entities.get("exam_type"):
            scores[AgentType.EXAM_CONSULT] += 0.12
        if entities.get("difficulty"):
            scores[AgentType.COURSE_RECOMMEND] += 0.10

        return {agent_type: round(score, 3) for agent_type, score in scores.items()}

    @staticmethod
    def _routing_reason(
        req: Request,
        scores: Dict[AgentType, float],
        primary_agent: AgentType,
        supporting_agents: List[AgentType],
    ) -> str:
        score_text = ", ".join(
            f"{agent_type.value}={score:.2f}"
            for agent_type, score in sorted(scores.items(), key=lambda item: item[1], reverse=True)
        )
        support_text = ", ".join(agent.value for agent in supporting_agents) or "none"
        intent = req.intent.value if req.intent else "unknown"
        return (
            f"intent={intent}, group={req.intent_group or 'unknown'}, "
            f"primary={primary_agent.value}, supporting={support_text}, scores=[{score_text}]"
        )

    def _collaboration_targets(self, req: Request) -> List[AgentType]:
        """检测复合教育请求需要哪些专职 Agent 并行协作。"""
        msg = (req.message or "").lower()
        targets: List[AgentType] = []

        signals: List[Tuple[AgentType, Tuple[IntentCategory, ...], List[str]]] = [
            (
                AgentType.KNOWLEDGE_QA,
                (IntentCategory.KNOWLEDGE_QA, IntentCategory.CONCEPT_EXPLAIN, IntentCategory.FORMULA_DERIVATION),
                ["什么是", "几何意义", "原理", "公式推导", "讲一下", "解释一下", "区别"],
            ),
            (
                AgentType.HOMEWORK_TUTOR,
                (IntentCategory.HOMEWORK_TUTOR, IntentCategory.PROBLEM_SOLVING, IntentCategory.ERROR_DIAGNOSIS),
                ["作业", "这道题", "哪一步错", "哪里错", "错因", "批改", "解题思路", "没思路"],
            ),
            (
                AgentType.STUDY_PLAN,
                (IntentCategory.STUDY_PLAN, IntentCategory.SCHEDULE_PLANNING, IntentCategory.WEAKNESS_REVIEW),
                ["学习计划", "复习计划", "时间表", "周计划", "提分计划", "安排一个", "规划一下", "艾宾浩斯"],
            ),
            (
                AgentType.EXAM_CONSULT,
                (IntentCategory.EXAM_CONSULT, IntentCategory.EXAM_SYLLABUS, IntentCategory.EXAM_STRATEGY),
                ["考纲", "考试大纲", "分值", "高频考点", "备考策略", "答题策略"],
            ),
            (
                AgentType.COURSE_RECOMMEND,
                (IntentCategory.COURSE_RECOMMEND, IntentCategory.COURSE_MATCHING, IntentCategory.LEARNING_PATH),
                ["推荐课程", "推荐一门", "推荐个课", "选课", "网课", "刷题课", "提分课", "学习路线", "进阶路线"],
            ),
        ]

        for agent_type, intents, kws in signals:
            if req.intent in intents or any(kw in msg for kw in kws):
                targets.append(agent_type)

        deduped = list(dict.fromkeys(targets))
        return [agent_type for agent_type in deduped if self._pool.get(agent_type)]

    @staticmethod
    def _needs_clarification(req: Request) -> bool:
        if req.intent != IntentCategory.OTHER:
            return False
        text = (req.message or "").strip()
        if len(text) <= 2:
            return False
        return req.intent_confidence < 0.5

    def _best_agent(self, agent_type: AgentType) -> Optional[BaseAgent]:
        agents = self._pool.get(agent_type, [])
        if not agents:
            return None
        return max(agents, key=lambda a: a.stats.routing_score())

    async def _execute(self, req: Request, agent_type: AgentType) -> AgentResponse:
        agent = self._best_agent(agent_type)
        if agent is None:
            agent = self._best_agent(AgentType.GENERAL)
        if agent is None:
            return AgentResponse(
                agent_type=AgentType.GENERAL,
                content="辅导服务暂时不可用，请稍后重试。",
                success=False,
            )

        response = await agent.handle(req)

        if not response.success and agent_type not in (AgentType.GENERAL, AgentType.ESCALATION):
            logger.warning("%s 失败，降级到 GeneralAgent", agent_type.value)
            fallback = self._best_agent(AgentType.GENERAL)
            if fallback:
                response = await fallback.handle(req)

        return response

    # ── 统计（供 Monitor 读取）────────────────────────────────────────────────

    def get_stats(self) -> Dict[str, Any]:
        result = {}
        for agent_type, agents in self._pool.items():
            for i, agent in enumerate(agents):
                key = f"{agent_type.value}_{i}"
                result[key] = {
                    "total":           agent.stats.total,
                    "success_rate":    round(agent.stats.success_rate, 3),
                    "avg_ms":          round(agent.stats.avg_ms, 1),
                    "monitor_penalty": round(agent.stats.monitor_penalty, 3),
                    "routing_score":   round(agent.stats.routing_score(), 3),
                    "role":            agent.profile.role,
                    "workflow":        list(agent.profile.workflow),
                    "tool_scope":      list(agent.profile.tool_scope),
                    "available_tools": list(agent.get_tools()),
                    "model":           agent._model,
                }
        return result

    def update_routing_penalties(self, penalties: Dict[str, float]) -> None:
        for agent_type, agents in self._pool.items():
            for i, agent in enumerate(agents):
                key = f"{agent_type.value}_{i}"
                penalty = penalties.get(key, 0.0)
                agent.stats.monitor_penalty = min(max(penalty, 0.0), 0.9)
