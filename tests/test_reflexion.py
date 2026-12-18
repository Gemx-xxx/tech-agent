"""
知路教育辅导平台 —— Reflexion 跨会话反思、CORRECTION 纠偏意图与 Bad Case 闭环测试套件
"""
from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage

from agents.agent_orchestrator import AgentOrchestrator, AgentType, Request
from core.embedding import EmbeddingService
from core.intent_recognizer import IntentCategory, IntentRecognizer, UrgencyLevel
from memory.reflection_memory import BadCaseStore, ReflectionMemory, redact_pii
from tests.test_langgraph_orchestration import FakeLangChainChatModel
from tests.test_milvus_migration import FakeMilvusClient


def _make_orchestrator(
    *,
    agent_models: Optional[Dict[AgentType, FakeLangChainChatModel]] = None,
    critic_model: Optional[FakeLangChainChatModel] = None,
    reflection_memory: Optional[ReflectionMemory] = None,
    bad_case_store: Optional[BadCaseStore] = None,
    rag_tool_manager: Optional[Any] = None,
) -> AgentOrchestrator:
    orch = AgentOrchestrator(
        api_key="dummy-key",
        model="test-model",
        rag_tool_manager=rag_tool_manager,
        reflection_memory=reflection_memory,
        bad_case_store=bad_case_store,
        use_langchain_model=False,
        critic_chat_model=critic_model,
    )
    defaults = {
        AgentType.GENERAL: "你好！请告诉我学科和学习目标，我来帮你精准安排。",
        AgentType.KNOWLEDGE_QA: "导数的几何意义是曲线在该点处切线的斜率，注意可导必连续但连续不一定可导。",
        AgentType.HOMEWORK_TUTOR: "我们先不直接给答案：第一步先确定函数定义域，你觉得 x 应该满足什么条件？",
        AgentType.STUDY_PLAN: "已为你定制两周高数复习计划：前 6 天夯实概念、中间 5 天刷题、最后 3 天模考复盘。",
        AgentType.EXAM_CONSULT: "考研 408 满分 150 分（数据结构45+计组45+OS35+计网25）。",
        AgentType.COURSE_RECOMMEND: "推荐 CS-101 零基础入门班（24学时），先试听确认节奏。",
    }
    for at, agents in orch._pool.items():
        if at is AgentType.ESCALATION:
            continue
        model = (agent_models or {}).get(at) or FakeLangChainChatModel(reply_text=defaults[at])
        for agent in agents:
            agent._chat_model = model
    orch._composer._chat_model = FakeLangChainChatModel(
        reply_text="【融合解答】先理清导数几何意义，再执行两周分阶段高数复习计划。"
    )
    return orch


def test_correction_intent_does_not_collide_with_error_diagnosis():
    recognizer = IntentRecognizer(api_key="dummy")

    corr = recognizer._pattern_recognize("你刚刚答非所问了，没有答到点子上")
    assert corr["intent"] is IntentCategory.CORRECTION

    corr2 = recognizer._pattern_recognize("刚才讲得太抽象，换种讲法再解释一下")
    assert corr2["intent"] is IntentCategory.CORRECTION

    # 正常作业错题诊断绝对不能被误判为 CORRECTION
    err = recognizer._pattern_recognize("我这道概率题算出来是1/3但答案不对，帮我看看哪一步错了")
    assert err["intent"] is IntentCategory.ERROR_DIAGNOSIS


def test_reflection_memory_milvus_schema_dedup_pii_and_guardrail():
    fake_milvus = FakeMilvusClient()
    emb = EmbeddingService(api_key="", dim=64)
    rm = ReflectionMemory(
        milvus_client=fake_milvus,
        embedding_service=emb,
        collection_name="zhilu_reflection_test",
    )

    assert fake_milvus.has_collection("zhilu_reflection_test")
    schema = fake_milvus.collections["zhilu_reflection_test"]["schema"]
    agent_field = next(f for f in schema.fields if f.name == "agent_type")
    assert agent_field.is_partition_key is True

    # 防毒护栏：未验证教训禁止入库
    rejected = rm.save_lesson(
        agent_type="homework_tutor",
        query_pattern="高数极值题",
        failure_reason="policy_violation",
        lesson="不应入库的未验证反思",
        verified=False,
    )
    assert rejected is None
    assert rm.count() == 0

    # PII 脱敏 + 写入 + 去重计频
    saved1 = rm.save_lesson(
        agent_type="homework_tutor",
        query_pattern="高数作业求函数极值题怎么写 手机13800138000",
        failure_reason="policy_violation",
        lesson="作业辅导严禁首轮直接吐最终答案，必须先给定义域启发提示并提问。",
        subject="高等数学",
        verified=True,
    )
    assert saved1 is not None
    assert "13800138000" not in saved1.query_pattern
    assert "[PHONE]" in saved1.query_pattern
    assert rm.count() == 1

    # 相同教训重复保存应去重并累加 hit_count
    saved2 = rm.save_lesson(
        agent_type="homework_tutor",
        query_pattern="高数作业求函数极值题怎么写 手机13800138000",
        failure_reason="policy_violation",
        lesson="作业辅导严禁首轮直接吐最终答案，必须先给定义域启发提示并提问。",
        subject="高等数学",
        verified=True,
    )
    assert saved2 is not None and saved2.hit_count == 2
    assert rm.count() == 1

    # 同 Agent 高相关召回命中，跨 Agent 分区不泄露
    hits = rm.recall_lessons(
        query="高数作业求函数极值题怎么写",
        agent_type="homework_tutor",
        subject="高等数学",
        top_k=2,
        min_score=0.5,
    )
    assert len(hits) == 1
    assert "苏格拉底" in hits[0].lesson or "启发提示" in hits[0].lesson

    cross_hits = rm.recall_lessons(
        query="高数作业求函数极值题怎么写",
        agent_type="knowledge_qa",
        top_k=2,
        min_score=0.5,
    )
    assert cross_hits == []


def test_reflexion_hard_rule_retry_saves_verified_lesson_and_recalls_next_session(tmp_path):
    emb = EmbeddingService(api_key="", dim=64)
    rm = ReflectionMemory(milvus_uri="", embedding_service=emb)
    bc_store = BadCaseStore(store_path=str(tmp_path / "bad_cases.jsonl"))

    # 第 1 次作业辅导违规直接吐最终答案（无引导问句）→ 触发 Reflexion 重试 → 第 2 次规范启发通过
    hw_model = FakeLangChainChatModel(
        responses=[
            AIMessage(content="最终答案是 x=2，把过程照着写上去就行了。"),
            AIMessage(content="我们先不直接给答案：第一步先判断函数 x*ln(x) 的定义域，你觉得 x 必须满足什么条件？"),
            AIMessage(content="参考历史避坑经验：先一起看已知条件和定义域，你能写出第一步求导表达式吗？"),
        ]
    )
    orch = _make_orchestrator(
        agent_models={AgentType.HOMEWORK_TUTOR: hw_model},
        reflection_memory=rm,
        bad_case_store=bc_store,
    )

    req1 = Request(
        message="这道高数作业求函数 x*ln(x) 极值的题怎么写？",
        user_id="stu_ref_1",
        conv_id="conv_ref_1",
        intent=IntentCategory.HOMEWORK_TUTOR,
        intent_group="homework_tutor",
        urgency=UrgencyLevel.LOW,
        intent_confidence=0.95,
        entities={"subject": ["高等数学"], "topic": ["导数"]},
    )
    res1 = asyncio.run(orch.run(req1))

    assert res1.reflexion_retried is True
    assert res1.quality_passed is True
    assert "quality_gate(hard_fail:policy_violation)" in res1.graph_trace
    assert "reflect(retry=1->router)" in res1.graph_trace
    assert "reflection_saved" in res1.graph_trace
    assert "bad_case(P1)" in res1.graph_trace
    assert "定义域" in res1.response
    assert rm.count() == 1
    assert bc_store.stats()["by_priority"]["P1"] == 1

    # 验证重试轮次确实把负约束注入给了 Agent
    retry_prompt_text = "\n".join(str(m.content) for m in hw_model.invocations[1])
    assert "本轮反思纠偏硬约束" in retry_prompt_text

    # ── 跨会话 Reflexion 验证：新会话问相似题，首轮直接召回历史避坑经验且不再重试 ──
    req2 = Request(
        message="这道高数作业求函数 x*ln(x) 极值的题怎么做？",
        user_id="stu_ref_2",
        conv_id="conv_ref_2",
        intent=IntentCategory.HOMEWORK_TUTOR,
        intent_group="homework_tutor",
        urgency=UrgencyLevel.LOW,
        intent_confidence=0.95,
        entities={"subject": ["高等数学"], "topic": ["导数"]},
    )
    res2 = asyncio.run(orch.run(req2))
    assert res2.reflexion_retried is False
    assert res2.quality_passed is True
    assert len(res2.recalled_lessons) >= 1
    third_prompt_text = "\n".join(str(m.content) for m in hw_model.invocations[2])
    assert "历史教学反思避坑经验" in third_prompt_text


def test_reflexion_anti_poisoning_does_not_save_lesson_when_retry_still_fails(tmp_path):
    emb = EmbeddingService(api_key="", dim=64)
    rm = ReflectionMemory(milvus_uri="", embedding_service=emb)
    bc_store = BadCaseStore(store_path=str(tmp_path / "bad_cases_p0.jsonl"))

    # 两轮都泄露内部类名 KnowledgeQAAgent → 超过 max_retries=1 后停止重试，不污染反思库，记 P0 Bad Case
    bad_qa_model = FakeLangChainChatModel(
        responses=[
            AIMessage(content="我是 KnowledgeQAAgent，下面为你讲解导数几何意义。"),
            AIMessage(content="再次说明，我是 KnowledgeQAAgent，导数就是切线斜率。"),
        ]
    )
    orch = _make_orchestrator(
        agent_models={AgentType.KNOWLEDGE_QA: bad_qa_model},
        reflection_memory=rm,
        bad_case_store=bc_store,
    )

    req = Request(
        message="什么是导数的几何意义？",
        user_id="stu_poison",
        conv_id="conv_poison",
        intent=IntentCategory.CONCEPT_EXPLAIN,
        intent_group="knowledge_qa",
        urgency=UrgencyLevel.LOW,
        intent_confidence=0.92,
    )
    res = asyncio.run(orch.run(req))

    assert res.reflexion_retried is True
    assert res.quality_passed is False
    assert "reflection_saved" not in res.graph_trace
    assert "bad_case(P0)" in res.graph_trace
    assert rm.count() == 0
    assert bc_store.stats()["by_priority"]["P0"] == 1


def test_reflexion_rag_miss_triggers_relaxed_cross_layer_retry(tmp_path):
    class FlakyScoreRag:
        def __init__(self):
            self.calls: List[Dict[str, Any]] = []

        async def search_with_rewrite(self, tool_name, query, top_k=5, layer=None, subject=None):
            self.calls.append({"layer": layer, "subject": subject, "query": query})
            if layer is not None:
                # 首轮限定分层返回极低相关度（< 0.45）
                return type(
                    "R",
                    (),
                    {
                        "success": True,
                        "data": [{"title": "无关片段", "layer": layer, "score": 0.21, "content": "低相关内容"}],
                        "reranked": False,
                        "rewritten_queries": [query],
                    },
                )()
            # 放宽跨层检索后命中高分结果
            return type(
                "R",
                (),
                {
                    "success": True,
                    "data": [{"title": "导数几何意义精讲", "layer": "textbook", "score": 0.93, "content": "切线斜率与瞬时变化率"}],
                    "reranked": True,
                    "rewritten_queries": [query],
                },
            )()

    rag = FlakyScoreRag()
    emb = EmbeddingService(api_key="", dim=64)
    rm = ReflectionMemory(milvus_uri="", embedding_service=emb)
    bc_store = BadCaseStore(store_path=str(tmp_path / "rag_bc.jsonl"))
    orch = _make_orchestrator(rag_tool_manager=rag, reflection_memory=rm, bad_case_store=bc_store)

    req = Request(
        message="什么是导数的几何意义？",
        user_id="stu_rag_retry",
        conv_id="conv_rag_retry",
        intent=IntentCategory.CONCEPT_EXPLAIN,
        intent_group="knowledge_qa",
        urgency=UrgencyLevel.LOW,
        intent_confidence=0.94,
        entities={"subject": ["高等数学"], "topic": ["导数"]},
    )
    res = asyncio.run(orch.run(req, use_rag=True))

    assert len(rag.calls) == 2
    assert rag.calls[0]["layer"] == "textbook"
    assert rag.calls[1]["layer"] is None and rag.calls[1]["subject"] is None
    assert res.reflexion_retried is True
    assert res.quality_passed is True
    assert "reflect(retry=1->rag)" in res.graph_trace
    assert "rag(relaxed_all)" in res.graph_trace


def test_reflexion_stage2_llm_binary_checklist_critic(tmp_path):
    emb = EmbeddingService(api_key="", dim=64)
    rm = ReflectionMemory(milvus_uri="", embedding_service=emb)
    bc_store = BadCaseStore(store_path=str(tmp_path / "llm_critic_bc.jsonl"))

    # 灰色置信度区间（0.62）触发第二级 LLM 二元 Checklist 裁判 → reflect 提炼泛化教训 → 第二轮通过
    critic_model = FakeLangChainChatModel(
        responses=[
            AIMessage(
                content=(
                    '{"answers_core_question": false, "covers_all_sub_intents": true, '
                    '"matches_student_level": true, "failure_reason": "off_topic", '
                    '"fix_instruction": "学生问的是导数几何意义，请直接从切线斜率切入。"}'
                )
            ),
            AIMessage(
                content=(
                    '{"fix_instruction": "先用切线斜率讲清导数几何意义，再给一个抛物线例子。", '
                    '"generalized_lesson": "讲解导数几何意义时必须先从切线斜率直觉切入，不要跑偏去讲历史。"}'
                )
            ),
        ]
    )
    orch = _make_orchestrator(
        critic_model=critic_model,
        reflection_memory=rm,
        bad_case_store=bc_store,
    )

    req = Request(
        message="导数到底代表什么几何含义？",
        user_id="stu_critic",
        conv_id="conv_critic",
        intent=IntentCategory.CONCEPT_EXPLAIN,
        intent_group="knowledge_qa",
        urgency=UrgencyLevel.LOW,
        intent_confidence=0.62,  # 灰色置信度触发二级裁判
    )
    res = asyncio.run(orch.run(req))

    assert res.reflexion_retried is True
    assert res.quality_passed is True
    assert "quality_gate(llm_fail:off_topic)" in res.graph_trace
    assert "切线斜率直觉" in res.reflection_lesson
    assert rm.count() == 1


def test_correction_intent_ambiguous_vs_actionable_flows(tmp_path):
    bc_store = BadCaseStore(store_path=str(tmp_path / "corr_bc.jsonl"))
    orch = _make_orchestrator(bad_case_store=bc_store)

    # 1. 纯吐槽无新信息 → 记录 P0 Bad Case 并进入 3 选 1 引导澄清
    req_ambiguous = Request(
        message="你刚刚答非所问了，没有答到点子上",
        user_id="stu_corr_1",
        conv_id="conv_corr_1",
        history=[
            {"role": "user", "content": "帮我讲讲高等数学导数"},
            {"role": "assistant", "content": "牛顿和莱布尼茨发明了微积分..."},
        ],
        intent=IntentCategory.CORRECTION,
        intent_group="correction",
        urgency=UrgencyLevel.MEDIUM,
        intent_confidence=0.95,
    )
    async def _run_both():
        r1 = await orch.run(req_ambiguous)
        # 2. 吐槽 + 明确新诉求 → 记录 P0 Bad Case 并重路由到 StudyPlanAgent
        req_actionable = Request(
            message="你刚刚答非所问了，我要的是两周的高数复习计划！",
            user_id="stu_corr_2",
            conv_id="conv_corr_2",
            history=[
                {"role": "user", "content": "高数快期末了怎么办"},
                {"role": "assistant", "content": "导数是切线斜率..."},
            ],
            intent=IntentCategory.CORRECTION,
            intent_group="correction",
            urgency=UrgencyLevel.MEDIUM,
            intent_confidence=0.95,
            entities={"subject": ["高数"], "timeframe": ["两周"]},
        )
        r2 = await orch.run(req_actionable)
        await asyncio.sleep(0.05)
        return r1, r2

    res1, res2 = asyncio.run(_run_both())

    assert "correction_diagnose(ambiguous)" in res1.graph_trace
    assert "clarification" in res1.graph_trace
    assert "1." in res1.response and "2." in res1.response

    assert "correction_diagnose(actionable)" in res2.graph_trace
    assert res2.primary_agent is AgentType.STUDY_PLAN
    assert "两周高数复习计划" in res2.response
    assert bc_store.stats()["by_priority"]["P0"] >= 2


def test_exam_consult_compliance_notice_auto_patched_without_retry():
    orch = _make_orchestrator()
    req = Request(
        message="考研408分值分布是什么？",
        user_id="stu_exam",
        conv_id="conv_exam",
        intent=IntentCategory.EXAM_SYLLABUS,
        intent_group="exam_consult",
        urgency=UrgencyLevel.LOW,
        intent_confidence=0.95,
    )
    res = asyncio.run(orch.run(req))
    assert res.reflexion_retried is False
    assert "官方最新公告为准" in res.response


def test_fastapi_feedback_bad_cases_verify_and_reflections_endpoints(tmp_path):
    from fastapi.testclient import TestClient
    import api.main as api_main

    emb = EmbeddingService(api_key="", dim=64)
    rm = ReflectionMemory(milvus_uri="", embedding_service=emb)
    bc_store = BadCaseStore(store_path=str(tmp_path / "api_bad_cases.jsonl"))
    orch = _make_orchestrator(reflection_memory=rm, bad_case_store=bc_store)

    old_orch = api_main._orchestrator
    old_rm = api_main._reflection_memory
    old_bc = api_main._bad_case_store
    api_main._orchestrator = orch
    api_main._reflection_memory = rm
    api_main._bad_case_store = bc_store
    try:
        client = TestClient(api_main.app, raise_server_exceptions=True)

        fb = client.post(
            "/feedback",
            json={
                "request_id": "req_demo_1",
                "conv_id": "conv_fb_1",
                "user_id": "stu_fb",
                "message": "帮我看看这步微分方程哪里算错了，手机13912345678",
                "assistant_reply": "这里直接给你讲一下微积分发展史...",
                "helpful": False,
                "failure_reason": "off_topic",
                "comment": "答非所问，没有诊断错因",
                "expected_intent": "error_diagnosis",
                "primary_agent": "homework_tutor",
                "subject": "高等数学",
            },
        )
        assert fb.status_code == 200
        fb_body = fb.json()
        assert fb_body["accepted"] is True
        assert fb_body["learned_intent"] is True
        case_id = fb_body["bad_case_id"]
        assert case_id

        listed = client.get("/bad-cases")
        assert listed.status_code == 200
        list_body = listed.json()
        assert list_body["stats"]["unique_cases"] == 1
        assert "[PHONE]" in list_body["items"][0]["message"]

        verified = client.post(
            f"/bad-cases/{case_id}/verify",
            json={
                "status": "verified",
                "lesson": "学生贴出推导步骤询问哪里算错时，必须先定位第一步出现偏差的算式并归类错因。",
                "promote_lesson": True,
                "reviewer_note": "教研审核通过",
                "subject": "高等数学",
            },
        )
        assert verified.status_code == 200
        v_body = verified.json()
        assert v_body["status"] == "verified"
        assert v_body["promoted_lesson_id"] is not None

        refs = client.get("/reflections?agent_type=homework_tutor")
        assert refs.status_code == 200
        ref_body = refs.json()
        assert ref_body["backend"]["count"] == 1
        assert "定位第一步出现偏差" in ref_body["items"][0]["lesson"]
    finally:
        api_main._orchestrator = old_orch
        api_main._reflection_memory = old_rm
        api_main._bad_case_store = old_bc
        assert redact_pii("test@example.com") == "[EMAIL]"
