"""
复合任务按需拆解（TaskDecomposer）与 DAG 两波调度（Wave 1 并行 -> Wave 2 依赖接力）单元测试：
  1. 规则门控：单 Agent 请求 0ms 跳过，不触发拆解 LLM；
  2. 代码护栏：白名单过滤、漏拆目标自动补全、Kahn 环检测退化全并行、最大 2 波深度拍平；
  3. 无依赖复合请求：Wave 1 并行派发且各专职 Agent 仅收到各自专属 sub_query（不越界）；
  4. 有依赖复合请求（先诊错 -> 再按错因排计划）：Wave 1 跑完进 wave_gate，保留 Wave 1 结果并把
     前置专家分析结论注入 Wave 2 上下文，两波成果共同进入 composer 融合；
  5. 长文本只读挂载（include_raw_material）与拆解 LLM 异常自动降级原句广播。
"""
from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List

from langchain_core.messages import AIMessage

from agents.agent_orchestrator import AgentOrchestrator, AgentType, Request
from core.intent_recognizer import IntentCategory
from core.task_decomposer import TaskDecomposer, sanitize_and_validate_subtasks


class _SpyDecomposerModel:
    def __init__(self, reply: str = "", raise_err: bool = False):
        self.reply = reply
        self.raise_err = raise_err
        self.calls = 0

    async def ainvoke(self, messages):
        self.calls += 1
        if self.raise_err:
            raise RuntimeError("decomposer timeout")
        return AIMessage(content=self.reply)


def test_task_decomposer_single_agent_bypasses_llm():
    decomposer = TaskDecomposer(enabled=True)
    spy = _SpyDecomposerModel("[]")

    async def _run():
        subtasks, mode = await decomposer.decompose(
            message="解释一下导数的几何意义",
            primary_agent="knowledge_qa",
            supporting_agents=[],
            chat_model=spy,
        )
        assert mode == "single_bypass"
        assert spy.calls == 0
        assert len(subtasks) == 1
        assert subtasks[0]["agent"] == "knowledge_qa"
        assert subtasks[0]["sub_query"] == "解释一下导数的几何意义"
        assert subtasks[0]["depends_on"] == []

    asyncio.run(_run())


def test_sanitize_subtasks_cycle_detection_whitelist_and_depth_flattening():
    # 1) 循环依赖 t1 <-> t2 必须自动清空 depends_on 退化为全并行
    cyclic = [
        {"task_id": "t1", "agent": "homework_tutor", "sub_query": "诊错", "depends_on": ["t2"]},
        {"task_id": "t2", "agent": "study_plan", "sub_query": "排计划", "depends_on": ["t1"]},
        {"task_id": "t3", "agent": "fake_hacker_agent", "sub_query": "越权", "depends_on": []},
    ]
    cleaned = sanitize_and_validate_subtasks(
        cyclic,
        message="原句",
        primary_agent="homework_tutor",
        supporting_agents=["study_plan"],
    )
    assert cleaned is not None
    assert [t["agent"] for t in cleaned] == ["homework_tutor", "study_plan"]
    assert all(t["depends_on"] == [] for t in cleaned)

    # 2) 3 级链式依赖自动拍平为最多 2 波（t3 改为直接依赖 Wave 1 的 t1）
    deep_chain = [
        {"task_id": "t1", "agent": "knowledge_qa", "sub_query": "讲概念", "depends_on": []},
        {"task_id": "t2", "agent": "study_plan", "sub_query": "排计划", "depends_on": ["t1"]},
        {"task_id": "t3", "agent": "course_recommend", "sub_query": "推课程", "depends_on": ["t2"]},
    ]
    flattened = sanitize_and_validate_subtasks(
        deep_chain,
        message="原句",
        primary_agent="knowledge_qa",
        supporting_agents=["study_plan", "course_recommend"],
    )
    assert flattened is not None
    by_id = {t["task_id"]: t for t in flattened}
    assert by_id["t1"]["depends_on"] == []
    assert by_id["t2"]["depends_on"] == ["t1"]
    assert by_id["t3"]["depends_on"] == ["t1"]


def test_langgraph_independent_subtasks_dispatch_distinct_subqueries_in_wave1():
    decomposer_reply = json.dumps(
        [
            {
                "task_id": "t1",
                "agent": "knowledge_qa",
                "sub_query": "用通俗直观的方式讲解高等数学导数的几何意义及驻点易错点（不要推荐课程）",
                "depends_on": [],
                "include_raw_material": False,
            },
            {
                "task_id": "t2",
                "agent": "course_recommend",
                "sub_query": "为考研数学二学生推荐高等数学导数专题的强化网课",
                "depends_on": [],
                "include_raw_material": False,
            },
        ],
        ensure_ascii=False,
    )
    decomposer_model = _SpyDecomposerModel(decomposer_reply)

    orch = AgentOrchestrator(
        api_key="dummy",
        use_langchain_model=False,
        enable_llm_critic=False,
        enable_task_decompose=True,
        decomposer_chat_model=decomposer_model,
    )

    assert "task_decompose" in orch.get_graph_nodes()
    assert "wave_gate" in orch.get_graph_nodes()

    received: Dict[str, Dict[str, str]] = {}

    def _make_agent_stub(name: str, reply: str):
        class _Stub:
            def bind_tools(self, tools):
                return self

            async def ainvoke(self, messages):
                received[name] = {
                    "user_msg": str(messages[-1].content),
                    "all_text": "\n".join(str(m.content) for m in messages),
                }
                return AIMessage(content=reply)

        return _Stub()

    orch._pool[AgentType.KNOWLEDGE_QA][0]._chat_model = _make_agent_stub(
        "knowledge_qa", "导数的几何意义是曲线在某点切线的斜率，驻点不一定是极值点。"
    )
    orch._pool[AgentType.COURSE_RECOMMEND][0]._chat_model = _make_agent_stub(
        "course_recommend", "推荐考研数学二高数强化专题网课，配合真题演练。"
    )

    # 让 composer 直接走确定性拼接（无 chat_model/fake client）
    orch._composer._chat_model = None

    async def _run():
        res = await orch.run(
            Request(
                user_id="stu_dec_1",
                conv_id="conv_dec_1",
                message="解释一下高数导数的几何意义，顺便帮我推荐一门考研数学二网课",
                intent=IntentCategory.KNOWLEDGE_QA,
                intent_group="knowledge",
                entities={"subject": ["高等数学"], "exam_type": ["考研数学二"]},
            ),
            use_memory=False,
            use_rag=False,
        )
        assert decomposer_model.calls == 1
        assert len(res.decomposed_subtasks) == 2
        assert "knowledge_qa" in received and "course_recommend" in received
        # 验证两个 Agent 收到的是各自改写后的专属 sub_query，而不是整句混合原话
        assert "不要推荐课程" in received["knowledge_qa"]["user_msg"]
        assert "推荐高等数学导数专题的强化网课" in received["course_recommend"]["user_msg"]
        assert "wave_gate(done)" in res.graph_trace
        assert not any(t.startswith("wave_gate(wave2:") for t in res.graph_trace)
        assert "切线的斜率" in res.response and "强化专题网课" in res.response

    asyncio.run(_run())


def test_langgraph_dependent_subtasks_run_wave1_then_wave2_with_upstream_context():
    """核心验证：先诊错（Wave 1: homework_tutor）-> 再按错因排计划（Wave 2: study_plan）。"""
    decomposer_reply = json.dumps(
        [
            {
                "task_id": "t1",
                "agent": "homework_tutor",
                "sub_query": "针对学生定积分三角换元题算出 2 的过程定位错因并给出启发式提问",
                "depends_on": [],
                "include_raw_material": True,
            },
            {
                "task_id": "t2",
                "agent": "study_plan",
                "sub_query": "根据前置诊断出的定积分换元薄弱点，为学生制定一份 3 天补弱复习计划",
                "depends_on": ["t1"],
                "include_raw_material": False,
            },
        ],
        ensure_ascii=False,
    )
    decomposer_model = _SpyDecomposerModel(decomposer_reply)

    orch = AgentOrchestrator(
        api_key="dummy",
        use_langchain_model=False,
        enable_llm_critic=False,
        enable_task_decompose=True,
        decomposer_chat_model=decomposer_model,
    )

    exec_order: List[str] = []
    captured: Dict[str, str] = {}

    def _make_ordered_stub(name: str, reply: str):
        class _Stub:
            def bind_tools(self, tools):
                return self

            async def ainvoke(self, messages):
                exec_order.append(name)
                captured[name] = "\n".join(str(m.content) for m in messages)
                return AIMessage(content=reply)

        return _Stub()

    orch._pool[AgentType.HOMEWORK_TUTOR][0]._chat_model = _make_ordered_stub(
        "homework_tutor",
        "错因定位：你在定积分第二类换元时忘记同步更换积分上下限（换元必换限）。先试着重新算一下 x=0 和 x=1 对应的新变量 t 的上下限？",
    )
    orch._pool[AgentType.STUDY_PLAN][0]._chat_model = _make_ordered_stub(
        "study_plan",
        "针对“换元漏换限”高频错因，为你安排 3 天补弱计划：Day1 梳理换元上下限转换口诀，Day2 精刷 10 道定积分换元题，Day3 复盘错题。",
    )
    orch._composer._chat_model = None

    long_question = (
        "这道高数定积分作业题我算出来是 2，不知道哪一步错了，请先帮我诊断错因，再针对我的错因制定一个 3 天补弱复习计划。"
        + "【题干补充材料：计算 ∫_0^1 sqrt(1-x^2) dx，我的步骤是令 x=sin t，直接代回原上下限 0 到 1 进行积分】" * 3
    )

    async def _run():
        res = await orch.run(
            Request(
                user_id="stu_wave_2",
                conv_id="conv_wave_2",
                message=long_question,
                intent=IntentCategory.ERROR_DIAGNOSIS,
                intent_group="homework",
                entities={"subject": ["高等数学"], "timeframe": ["3天"]},
            ),
            use_memory=False,
            use_rag=False,
        )
        # 1) 验证严格先后执行顺序：Wave 1 homework_tutor -> Wave 2 study_plan
        assert exec_order == ["homework_tutor", "study_plan"]
        assert "wave_gate(wave2:1)" in res.graph_trace
        assert "wave_gate(done)" in res.graph_trace
        # 2) 验证长材料只读挂载：Wave 1 标记 include_raw_material=True 收到了原始长题干，Wave 2 未重复挂载长题干
        assert "学生原始长材料" in captured["homework_tutor"]
        assert "学生原始长材料" not in captured["study_plan"]
        # 3) 验证 Wave 2 拿到了 Wave 1 的前置专家诊断结论
        assert "前置专家分析结论" in captured["study_plan"]
        assert "忘记同步更换积分上下限" in captured["study_plan"]
        # 4) 验证 Wave 1 与 Wave 2 成果全部保留并融合进最终回复
        assert "忘记同步更换积分上下限" in res.response
        assert "3 天补弱计划" in res.response

    asyncio.run(_run())


def test_task_decomposer_failure_gracefully_falls_back_to_parallel_broadcast():
    broken_model = _SpyDecomposerModel(raise_err=True)
    orch = AgentOrchestrator(
        api_key="dummy",
        use_langchain_model=False,
        enable_llm_critic=False,
        enable_task_decompose=True,
        decomposer_chat_model=broken_model,
    )

    received: Dict[str, str] = {}

    def _make_stub(name: str, reply: str):
        class _Stub:
            def bind_tools(self, tools):
                return self

            async def ainvoke(self, messages):
                received[name] = str(messages[-1].content)
                return AIMessage(content=reply)

        return _Stub()

    orch._pool[AgentType.KNOWLEDGE_QA][0]._chat_model = _make_stub("knowledge_qa", "特征值原理解析完毕。")
    orch._pool[AgentType.STUDY_PLAN][0]._chat_model = _make_stub("study_plan", "线性代数两周复习计划完毕。")
    orch._composer._chat_model = None

    orig_msg = "讲一下线性代数特征值的几何意义，顺便帮我安排一个两周复习计划"

    async def _run():
        res = await orch.run(
            Request(
                user_id="stu_fb",
                conv_id="conv_fb",
                message=orig_msg,
                intent=IntentCategory.KNOWLEDGE_QA,
                intent_group="knowledge",
            ),
            use_memory=False,
            use_rag=False,
        )
        assert broken_model.calls == 1
        assert any("fallback_broadcast" in t for t in res.graph_trace)
        assert received["knowledge_qa"] == orig_msg
        assert received["study_plan"] == orig_msg
        assert "特征值原理解析完毕" in res.response
        assert "两周复习计划完毕" in res.response

    asyncio.run(_run())
