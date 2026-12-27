"""
知路教育辅导平台 —— 复合任务按需拆解器（Query Decomposition + DAG 依赖校验）

核心设计（规则门控 + 轻量 LLM 结构化改写 + 代码校验与降级）：
  1. 规则门控：单 Agent 请求直接 0ms 跳过，仅复合多领域请求（len(targets) > 1）才触发 LLM 拆解；
  2. 结构化改写：针对 Router 已圈定的 2~3 个专职 Agent，由轻量 LLM 将原句改写为语义自包含、
     职责边界清晰的专属 sub_query，并标注是否存在前置依赖（depends_on）与是否需要挂载原始长材料
     （include_raw_material，避免 LLM 抄写长题干出错）；
  3. 确定性代码护栏：
     - Pydantic Schema 严格校验 + 目标 Agent 白名单过滤 + 总数 <= 3；
     - 拓扑环检测（Kahn 算法）：若 LLM 输出循环依赖，自动清空 depends_on 退化为全并行；
     - 限制最大执行波次 <= 2（Wave 1 并行 + Wave 2 接力）；
     - 任何 LLM 异常、超时或解析失败均自动降级为原句并发广播，保证主链路 100% 高可用。
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, ConfigDict, Field

from core.langchain_llm import extract_langchain_text

logger = logging.getLogger(__name__)


AGENT_ROLE_SUMMARIES: Dict[str, str] = {
    "general": "通用学习导诊与模糊诉求澄清",
    "knowledge_qa": "学科概念原理解析、公式推导与易错点辨析（不写复习时间表、不推课）",
    "homework_tutor": "作业题干拆解、学生作答错因诊断与苏格拉底式启发引导（不写复习时间表、不推课）",
    "study_plan": "个性化复习计划、时间表排期、薄弱点补弱安排与艾宾浩斯复习节奏（不讲长篇概念推导）",
    "exam_consult": "考试大纲、题型分值占比、高频考点与备考应试策略",
    "course_recommend": "按基础与目标匹配课程与学习进阶路线",
    "escalation": "人工教研/班主任确定性交接",
}


class SubTaskSpec(BaseModel):
    """单条拆分后的子任务标准 Schema。"""

    model_config = ConfigDict(extra="ignore")

    task_id: str = "t1"
    agent: str
    sub_query: str
    depends_on: List[str] = Field(default_factory=list)
    include_raw_material: bool = False
    is_primary: bool = False


def build_fallback_subtasks(
    *,
    message: str,
    primary_agent: str,
    supporting_agents: Sequence[str],
) -> List[Dict[str, Any]]:
    """
    确定性兜底拆解（单任务透传 / 拆解失败降级原句并行广播）：
    所有子任务无前置依赖（Wave 1 全并行）。
    """
    targets: List[Tuple[str, bool]] = [(primary_agent, True)]
    seen: Set[str] = {primary_agent}
    for sup in supporting_agents:
        if sup and sup not in seen:
            targets.append((sup, False))
            seen.add(sup)

    subtasks: List[Dict[str, Any]] = []
    for idx, (agent, is_primary) in enumerate(targets[:3], start=1):
        subtasks.append(
            SubTaskSpec(
                task_id=f"t{idx}",
                agent=agent,
                sub_query=message,
                depends_on=[],
                include_raw_material=False,
                is_primary=is_primary,
            ).model_dump()
        )
    return subtasks


def _has_cycle(tasks: List[SubTaskSpec]) -> bool:
    """使用 Kahn 拓扑排序检测子任务依赖图是否存在环。"""
    id_set = {t.task_id for t in tasks}
    in_degree: Dict[str, int] = {t.task_id: 0 for t in tasks}
    adj: Dict[str, List[str]] = {t.task_id: [] for t in tasks}

    for t in tasks:
        for dep in t.depends_on:
            if dep in id_set and dep != t.task_id:
                adj[dep].append(t.task_id)
                in_degree[t.task_id] += 1

    queue = [tid for tid, deg in in_degree.items() if deg == 0]
    visited = 0
    while queue:
        cur = queue.pop(0)
        visited += 1
        for nxt in adj[cur]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)
    return visited != len(tasks)


def sanitize_and_validate_subtasks(
    raw_items: List[Any],
    *,
    message: str,
    primary_agent: str,
    supporting_agents: Sequence[str],
) -> Optional[List[Dict[str, Any]]]:
    """
    对 LLM 返回的子任务数组执行严格白名单、去重、无环与两波深度校验。
    若校验后为空或缺少全部目标，返回 None 交由调用方回退默认并行拆解。
    """
    allowed_agents: List[str] = [primary_agent] + [
        a for a in supporting_agents if a and a != primary_agent
    ]
    allowed_set = set(allowed_agents)

    validated: List[SubTaskSpec] = []
    used_agents: Set[str] = set()
    used_ids: Set[str] = set()

    for idx, raw in enumerate(raw_items or [], start=1):
        if not isinstance(raw, dict):
            continue
        agent = str(raw.get("agent", "")).strip().lower()
        sub_query = str(raw.get("sub_query", "")).strip()
        if agent not in allowed_set or agent in used_agents or not sub_query:
            continue

        raw_tid = str(raw.get("task_id", "")).strip() or f"t{idx}"
        if raw_tid in used_ids:
            seq = idx
            candidate = f"t{seq}"
            while candidate in used_ids:
                seq += 1
                candidate = f"t{seq}"
            raw_tid = candidate

        raw_deps = raw.get("depends_on")
        if isinstance(raw_deps, str):
            raw_deps = [raw_deps]
        elif not isinstance(raw_deps, list):
            raw_deps = []
        deps = [str(d).strip() for d in raw_deps if str(d).strip() and str(d).strip() != raw_tid]

        validated.append(
            SubTaskSpec(
                task_id=raw_tid,
                agent=agent,
                sub_query=sub_query[:800],
                depends_on=deps,
                include_raw_material=bool(raw.get("include_raw_material", False)),
                is_primary=(agent == primary_agent),
            )
        )
        used_agents.add(agent)
        used_ids.add(raw_tid)
        if len(validated) >= 3:
            break

    if not validated:
        return None

    # 补全 Router 已选中但 LLM 漏拆的目标 Agent（确保不漏答任何已路由的领域）
    for agent in allowed_agents:
        if agent not in used_agents and len(validated) < 3:
            tid = f"t{len(validated) + 1}"
            while tid in used_ids:
                tid = f"{tid}_x"
            validated.append(
                SubTaskSpec(
                    task_id=tid,
                    agent=agent,
                    sub_query=message,
                    depends_on=[],
                    include_raw_material=False,
                    is_primary=(agent == primary_agent),
                )
            )
            used_agents.add(agent)
            used_ids.add(tid)

    # 清洗不存在的依赖 ID
    valid_ids = {t.task_id for t in validated}
    for t in validated:
        t.depends_on = [d for d in dict.fromkeys(t.depends_on) if d in valid_ids and d != t.task_id]

    # 环检测：发现循环依赖或没有任何 Wave 1 入口时，清空依赖退化为安全全并行
    if _has_cycle(validated) or not any(not t.depends_on for t in validated):
        logger.warning("检测到子任务循环依赖，自动清空 depends_on 退化为全并行")
        for t in validated:
            t.depends_on = []

    # 限制最大依赖深度为 2 波（Wave 1 -> Wave 2）：若出现 3 级链式依赖，拍平到依赖 Wave 1
    wave1_ids = {t.task_id for t in validated if not t.depends_on}
    for t in validated:
        if t.depends_on:
            flattened_deps = [d for d in t.depends_on if d in wave1_ids]
            t.depends_on = flattened_deps or [next(iter(wave1_ids))]

    # 保证主 Agent 标记准确
    if not any(t.is_primary for t in validated):
        validated[0].is_primary = True

    return [t.model_dump() for t in validated]


def partition_wave_tasks(
    subtasks: List[Dict[str, Any]],
    completed_task_ids: Set[str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    按已完成任务集合切分当前可执行波次与尚未就绪的剩余任务：
      返回 (ready_now, still_waiting)
    """
    ready_now: List[Dict[str, Any]] = []
    still_waiting: List[Dict[str, Any]] = []
    for task in subtasks:
        tid = str(task.get("task_id", ""))
        if tid in completed_task_ids:
            continue
        deps = [str(d) for d in (task.get("depends_on") or []) if str(d)]
        if all(d in completed_task_ids for d in deps):
            ready_now.append(task)
        else:
            still_waiting.append(task)
    return ready_now, still_waiting


class TaskDecomposer:
    """
    复合教育问题按需拆解器：
      - 单 Agent 请求：0ms 直接跳过；
      - 多 Agent 复合请求：调用轻量 LLM 拆成自包含 sub_query + depends_on 依赖图；
      - 异常/未配置 LLM：无缝降级为原句并发广播。
    """

    LONG_MATERIAL_THRESHOLD = 240

    def __init__(self, *, enabled: bool = True):
        self.enabled = bool(enabled)

    async def decompose(
        self,
        *,
        message: str,
        primary_agent: str,
        supporting_agents: Sequence[str],
        history: Optional[List[Dict[str, str]]] = None,
        entities: Optional[Dict[str, List[str]]] = None,
        chat_model: Optional[Any] = None,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """
        返回 (subtasks, mode):
          - mode == "single_bypass"   单 Agent 无需拆解（0ms 跳过）
          - mode == "llm_decomposed"  轻量 LLM 成功拆解为专属 sub_query（可能含 Wave 2 依赖）
          - mode == "fallback_broadcast" 降级回原句并发广播
        """
        clean_msg = (message or "").strip()
        sup_list = [a for a in (supporting_agents or []) if a and a != primary_agent]

        # 规则门控 1：单 Agent 或关停开关或人工升级 → 直接 0ms 跳过
        if not self.enabled or not sup_list or primary_agent == "escalation":
            return (
                build_fallback_subtasks(
                    message=clean_msg,
                    primary_agent=primary_agent,
                    supporting_agents=sup_list,
                ),
                "single_bypass" if not sup_list else "fallback_broadcast",
            )

        # 无可用轻量 LLM 时直接降级原句并行广播
        if chat_model is None:
            return (
                build_fallback_subtasks(
                    message=clean_msg,
                    primary_agent=primary_agent,
                    supporting_agents=sup_list,
                ),
                "fallback_broadcast",
            )

        targets = [primary_agent] + sup_list[:2]
        role_lines = "\n".join(
            f"- {ag}: {AGENT_ROLE_SUMMARIES.get(ag, '教育辅导专职模块')}"
            for ag in targets
        )
        recent_ctx = ""
        if history:
            tail = history[-4:]
            recent_ctx = "\n".join(
                f"{m.get('role', 'user')}: {str(m.get('content', ''))[:160]}"
                for m in tail
                if m.get("content")
            )
        ent_text = json.dumps(entities or {}, ensure_ascii=False)
        is_long_material = len(clean_msg) >= self.LONG_MATERIAL_THRESHOLD

        prompt = (
            "你是知路教育多 Agent 系统的任务拆解器。学生提出了一个包含多个诉求的复合问题，"
            "系统已选定以下专职 Agent 协作处理：\n"
            f"{role_lines}\n\n"
            "请将学生原句拆解为每个目标 Agent 专属的独立子问题，严格返回 JSON 数组（不要输出其他文字）。\n"
            "拆解硬规则：\n"
            "1. 每个目标 Agent 至多分配 1 条子任务，agent 字段只能从上述名单中选；\n"
            "2. sub_query 必须语义自包含（补全学科、知识点、考试类型等主语，去掉“它/这个/上面那题”等代词），"
            "且严格限定在该 Agent 自身职责内，避免互相越界抢答；\n"
            "3. 只有当后置任务**必须依赖**前置专家的分析结论（例如“先诊断错因 → 再根据诊断出的错因制定补弱计划”）时，"
            "才在 depends_on 中填写前置任务的 task_id；若两个诉求彼此独立（例如“讲概念 + 推荐网课”），depends_on 必须填 [] 以便并发执行；\n"
            "4. 若学生原文较长（含完整题干/长材料），sub_query 只写简洁任务指令不要逐字抄写原文，"
            "并对需要细看原材料的子任务将 include_raw_material 设为 true。\n\n"
            f"近期对话上下文（仅用于代词消解）：\n{recent_ctx or '无'}\n\n"
            f"已提取教育实体：{ent_text}\n"
            f"原文是否属于长材料：{'是' if is_long_material else '否'}\n"
            f"学生当前原始提问：\n{clean_msg[:2000]}\n\n"
            "返回格式（仅 JSON 数组）：\n"
            '[\n'
            '  {"task_id": "t1", "agent": "...", "sub_query": "...", "depends_on": [], "include_raw_material": false},\n'
            '  {"task_id": "t2", "agent": "...", "sub_query": "...", "depends_on": ["t1"], "include_raw_material": false}\n'
            ']'
        )

        try:
            import asyncio
            resp = await asyncio.wait_for(
                chat_model.ainvoke([HumanMessage(content=prompt)]),
                timeout=12.0,
            )
            raw = extract_langchain_text(getattr(resp, "content", resp))
            s, e = raw.find("["), raw.rfind("]") + 1
            if s < 0 or e <= s:
                raise ValueError("拆解器未返回合法 JSON 数组")
            parsed = json.loads(raw[s:e])
            if not isinstance(parsed, list):
                raise ValueError("拆解器返回非列表类型")

            validated = sanitize_and_validate_subtasks(
                parsed,
                message=clean_msg,
                primary_agent=primary_agent,
                supporting_agents=sup_list,
            )
            if validated:
                return validated, "llm_decomposed"
        except Exception as ex:
            logger.warning("复合任务 LLM 拆解失败，自动降级为原句并发广播: %s", ex)

        return (
            build_fallback_subtasks(
                message=clean_msg,
                primary_agent=primary_agent,
                supporting_agents=sup_list,
            ),
            "fallback_broadcast",
        )
