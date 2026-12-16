"""
知路教育辅导平台 —— LangGraph 多 Agent 编排自动化测试套件

覆盖范围：
  1. StateGraph 拓扑结构与 7 大教育专职 Agent 独立节点 + Mermaid 导出
  2. 原生 LangChain BaseChatModel.bind_tools + LangGraph ToolNode 工具闭环、白名单隔离与 Schema 守卫
  3. 复合教育请求的 LangGraph Send() 并行扇出协作 + ResponseComposer 融合
  4. 记忆入口/出口节点（memory_read / memory_write）与意图门控分层 RAG 节点（rag）
  5. 低置信度澄清分支（clarification）
  6. LangGraph interrupt() 人工审批暂停 + Command(resume=...) 批准/驳回重定向全流程
  7. astream_events 流式节点进度输出
  8. DeepSeek Anthropic / OpenAI 双协议 LLM 工厂与内容提取适配
  9. Monitor 性能降权路由反馈闭环兼容
"""
from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage

from agents.agent_orchestrator import (
    AgentOrchestrator,
    AgentType,
    Request,
)
from core.intent_recognizer import IntentCategory, IntentResult, UrgencyLevel
from core.langchain_llm import (
    extract_langchain_text,
    normalize_deepseek_openai_base_url,
    resolve_llm_config,
)
from memory.conversation_memory import MemoryContext, Message, MsgRole


class FakeLangChainChatModel:
    """模拟支持 bind_tools + ainvoke 的 LangChain BaseChatModel（无需真实网络）。"""

    def __init__(self, responses: Optional[List[AIMessage]] = None, reply_text: str = ""):
        self._responses = list(responses or [])
        self._reply_text = reply_text
        self.bound_tools: List[Any] = []
        self.invocations: List[List[Any]] = []

    def bind_tools(self, tools: List[Any]) -> "FakeLangChainChatModel":
        self.bound_tools = list(tools)
        return self

    async def ainvoke(self, messages: List[Any]) -> AIMessage:
        self.invocations.append(list(messages))
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content=self._reply_text or "已收到你的学习问题，下面为你分步解答。")


class FakeMemoryManager:
    """模拟 MemoryManager，验证 memory_read / memory_write 图节点复用。"""

    def __init__(self):
        self.read_calls: List[Dict[str, Any]] = []
        self.written_messages: List[Dict[str, Any]] = []
        self.profile_updates: List[Dict[str, Any]] = []

    async def get_context(self, user_id: str, conv_id: str, query: str = "") -> MemoryContext:
        self.read_calls.append({"user_id": user_id, "conv_id": conv_id, "query": query})
        return MemoryContext(
            recent_messages=[
                Message(role=MsgRole.USER, content="我高数基础比较薄弱"),
                Message(role=MsgRole.ASSISTANT, content="好的，我会从直觉和基础公式讲起。"),
            ],
            relevant_history=["上周在导数极值判定处出现过驻点混淆"],
            user_profile={"grade_level": "大一", "weak_topics": ["导数", "积分"]},
            summary="学生正在备考高数期末考",
        )

    async def add_message(self, user_id: str, conv_id: str, role: MsgRole, content: str) -> None:
        self.written_messages.append(
            {"user_id": user_id, "conv_id": conv_id, "role": role.value, "content": content}
        )

    async def update_profile(self, user_id: str, conv_id: str) -> None:
        self.profile_updates.append({"user_id": user_id, "conv_id": conv_id})


class FakeRagToolManager:
    """模拟 MCPToolManager，验证 rag 节点与共享 search_knowledge_base 工具复用。"""

    def __init__(self):
        self.calls: List[Dict[str, Any]] = []

    async def search_with_rewrite(
        self,
        tool_name: str,
        query: str,
        top_k: int = 5,
        layer: Optional[str] = None,
        subject: Optional[str] = None,
    ):
        self.calls.append(
            {
                "tool_name": tool_name,
                "query": query,
                "top_k": top_k,
                "layer": layer,
                "subject": subject,
            }
        )
        return type(
            "RagResult",
            (),
            {
                "success": True,
                "data": [
                    {
                        "title": "导数的几何意义与极值判定",
                        "layer": layer or "textbook",
                        "score": 0.94,
                        "content": "函数在点 x0 处的导数等于曲线在该点切线的斜率；驻点不一定是极值点。",
                    }
                ],
                "reranked": True,
                "rewritten_queries": [query, "导数 几何意义 切线斜率"],
            },
        )()


def _build_test_orchestrator(
    *,
    agent_models: Optional[Dict[AgentType, FakeLangChainChatModel]] = None,
    composer_model: Optional[FakeLangChainChatModel] = None,
    memory_manager: Optional[Any] = None,
    rag_tool_manager: Optional[Any] = None,
) -> AgentOrchestrator:
    orch = AgentOrchestrator(
        api_key="dummy-key",
        model="test-model",
        memory_manager=memory_manager,
        rag_tool_manager=rag_tool_manager,
        use_langchain_model=False,
    )
    default_replies = {
        AgentType.GENERAL: "你好！请告诉我学科和目标，我来帮你导诊分流。",
        AgentType.KNOWLEDGE_QA: "导数的几何意义是曲线在该点切线的斜率，注意连续不一定可导。",
        AgentType.HOMEWORK_TUTOR: "我们先不直接给答案：第一步先确定函数定义域，你觉得 x 应该满足什么条件？",
        AgentType.STUDY_PLAN: "建议分 3 个阶段执行两周每天 2 小时计划，并在第 1/2/4/7/15 天做艾宾浩斯复盘。",
        AgentType.EXAM_CONSULT: "考研 408 满分 150 分（数据结构45+计组45+OS35+计网25），具体以官方公告为准。",
        AgentType.COURSE_RECOMMEND: "推荐 CS-101 零基础入门班（24学时），前置仅需了解基本循环与函数语法。",
    }
    for agent_type, agents in orch._pool.items():
        if agent_type is AgentType.ESCALATION:
            continue
        custom = (agent_models or {}).get(agent_type)
        model = custom if custom is not None else FakeLangChainChatModel(reply_text=default_replies[agent_type])
        for agent in agents:
            agent._chat_model = model

    orch._composer._chat_model = composer_model or FakeLangChainChatModel(
        reply_text="【融合解答】先理解导数切线斜率的几何意义，再按两周三阶段每天 2 小时推进并结合艾宾浩斯复盘。"
    )
    return orch


def test_langgraph_topology_includes_all_seven_agents_and_mermaid():
    orch = _build_test_orchestrator()
    nodes = set(orch.get_graph_nodes())

    expected_nodes = {
        "memory_read",
        "intent",
        "clarification",
        "rag",
        "router",
        "human_approval",
        "composer",
        "memory_write",
        "agent_general",
        "agent_knowledge_qa",
        "agent_homework_tutor",
        "agent_study_plan",
        "agent_exam_consult",
        "agent_course_recommend",
        "agent_escalation",
    }
    assert expected_nodes.issubset(nodes)

    mermaid = orch.get_graph_mermaid()
    assert "router" in mermaid
    assert "human_approval" in mermaid
    assert "agent_knowledge_qa" in mermaid
    assert "agent_homework_tutor" in mermaid
    assert "agent_study_plan" in mermaid
    assert "agent_exam_consult" in mermaid
    assert "agent_course_recommend" in mermaid
    assert "agent_escalation" in mermaid
    assert "composer" in mermaid


def test_all_seven_specialist_agents_execute_through_langgraph():
    orch = _build_test_orchestrator()
    cases = [
        ("你好，请问怎么开始学习", IntentCategory.GREETING, "general", UrgencyLevel.LOW, AgentType.GENERAL),
        ("什么是导数的几何意义？", IntentCategory.CONCEPT_EXPLAIN, "knowledge_qa", UrgencyLevel.LOW, AgentType.KNOWLEDGE_QA),
        ("这道作业题我没思路，给我提示", IntentCategory.HOMEWORK_TUTOR, "homework_tutor", UrgencyLevel.LOW, AgentType.HOMEWORK_TUTOR),
        ("帮我规划两周每天2小时复习计划", IntentCategory.STUDY_PLAN, "study_plan", UrgencyLevel.LOW, AgentType.STUDY_PLAN),
        ("考研408题型分值怎么分布？", IntentCategory.EXAM_SYLLABUS, "exam_consult", UrgencyLevel.LOW, AgentType.EXAM_CONSULT),
        ("零基础推荐一门数据结构网课", IntentCategory.COURSE_RECOMMEND, "course_recommend", UrgencyLevel.LOW, AgentType.COURSE_RECOMMEND),
        ("我要立刻转人工班主任老师", IntentCategory.HUMAN_HANDOFF, "escalation", UrgencyLevel.CRITICAL, AgentType.ESCALATION),
    ]

    for msg, intent, group, urgency, expected_agent in cases:
        req = Request(
            message=msg,
            user_id="stu_all7",
            conv_id=f"conv_{expected_agent.value}",
            intent=intent,
            intent_group=group,
            urgency=urgency,
            intent_confidence=0.95,
        )
        res = asyncio.run(orch.run(req))
        assert res.primary_agent is expected_agent
        assert res.agent_type is expected_agent
        assert f"agent:{expected_agent.value}" in res.graph_trace
        assert "composer" in res.graph_trace
        assert res.response.strip() != ""
        if expected_agent is AgentType.ESCALATION:
            assert res.escalated is True

    stats = orch.get_stats()
    for agent_type in AgentType:
        assert stats[f"{agent_type.value}_0"]["total"] >= 1


def test_parallel_send_fanout_and_composer_fusion():
    orch = _build_test_orchestrator()
    req = Request(
        message="我高数导数总做错，先帮我讲一下导数几何意义，再给我安排一个两周每天2小时的提分计划",
        user_id="stu_multi",
        conv_id="conv_multi_1",
        intent=IntentCategory.CONCEPT_EXPLAIN,
        intent_group="knowledge_qa",
        urgency=UrgencyLevel.LOW,
        intent_confidence=0.92,
        entities={"subject": ["高数"], "topic": ["导数"], "timeframe": ["两周", "每天2小时"]},
    )
    res = asyncio.run(orch.run(req))

    assert res.primary_agent is AgentType.KNOWLEDGE_QA
    assert AgentType.STUDY_PLAN in res.supporting_agents
    assert AgentType.KNOWLEDGE_QA in res.agent_types
    assert AgentType.STUDY_PLAN in res.agent_types
    assert "agent:knowledge_qa" in res.graph_trace
    assert "agent:study_plan" in res.graph_trace
    assert "融合解答" in res.response


def test_langchain_bind_tools_and_langgraph_toolnode_roundtrip_and_whitelist():
    qa_model = FakeLangChainChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_card_1",
                        "name": "lookup_concept_card",
                        "args": {"concept": "导数", "subject": "高等数学"},
                    },
                    {
                        # 越权调用其他 Agent 的工具，必须被白名单守卫拦截
                        "id": "call_illegal_1",
                        "name": "match_courses",
                        "args": {"subject": "高等数学"},
                    },
                ],
            ),
            AIMessage(content="根据概念卡片：导数的几何意义是切线斜率，注意可导必连续但连续不一定可导。"),
        ]
    )
    orch = _build_test_orchestrator(agent_models={AgentType.KNOWLEDGE_QA: qa_model})
    req = Request(
        message="帮我查一下导数的定义和易错点",
        user_id="stu_tool",
        conv_id="conv_tool_1",
        intent=IntentCategory.CONCEPT_EXPLAIN,
        intent_group="knowledge_qa",
        urgency=UrgencyLevel.LOW,
        intent_confidence=0.95,
    )
    res = asyncio.run(orch.run(req))

    # 验证 bind_tools 确实绑定了 KnowledgeQAAgent 的白名单工具
    bound_names = {t.name for t in qa_model.bound_tools}
    assert {"lookup_concept_card", "build_concept_comparison", "search_knowledge_base"}.issubset(bound_names)
    assert "match_courses" not in bound_names

    assert res.tools_used == ["lookup_concept_card"]
    assert len(res.tool_traces) == 2
    by_name = {t["tool_name"]: t for t in res.tool_traces}
    assert by_name["lookup_concept_card"]["success"] is True
    assert by_name["match_courses"]["success"] is False
    assert "白名单" in by_name["match_courses"]["error"]
    assert "切线斜率" in res.response


def test_memory_and_rag_nodes_full_pipeline():
    fake_memory = FakeMemoryManager()
    fake_rag = FakeRagToolManager()
    qa_model = FakeLangChainChatModel(reply_text="结合你的大一高数薄弱画像和教材检索结果，导数本质是瞬时变化率。")
    orch = _build_test_orchestrator(
        agent_models={AgentType.KNOWLEDGE_QA: qa_model},
        memory_manager=fake_memory,
        rag_tool_manager=fake_rag,
    )

    async def fake_recognize(message: str, history=None):
        return IntentResult(
            intent=IntentCategory.CONCEPT_EXPLAIN,
            confidence=0.93,
            urgency=UrgencyLevel.LOW,
            intent_group="knowledge_qa",
            entities={"subject": ["高等数学"], "topic": ["导数"]},
            reasoning="mock",
            latency_ms=1.2,
            source_scores={"llm": 0.95, "embedding": 0.88, "pattern": 0.90},
        )

    orch._intent_recognizer.recognize = fake_recognize  # type: ignore[method-assign]

    req = Request(
        message="什么是导数的几何意义？",
        user_id="stu_full",
        conv_id="conv_full_1",
    )

    async def _run_and_flush():
        result = await orch.run(req, use_memory=True, use_rag=True)
        await asyncio.sleep(0)  # 让异步 update_profile 任务完成
        return result

    res = asyncio.run(_run_and_flush())

    assert res.knowledge_used is True
    assert res.knowledge_layer == "textbook"
    assert res.intent is IntentCategory.CONCEPT_EXPLAIN
    assert "memory_read" in res.graph_trace
    assert "intent" in res.graph_trace
    assert "rag(textbook)" in res.graph_trace
    assert "memory_write" in res.graph_trace

    assert len(fake_memory.read_calls) == 1
    assert len(fake_rag.calls) == 1
    assert fake_rag.calls[0]["layer"] == "textbook"
    assert fake_rag.calls[0]["subject"] == "高等数学"
    assert len(fake_memory.written_messages) == 2
    assert fake_memory.written_messages[0]["role"] == "user"
    assert fake_memory.written_messages[1]["role"] == "assistant"
    assert len(fake_memory.profile_updates) == 1

    # 验证记忆上下文和分层知识库上下文已注入给 Agent
    sent_text = "\n".join(str(m.content) for m in qa_model.invocations[0])
    assert "学生正在备考高数期末考" in sent_text
    assert "分层知识库检索结果" in sent_text


def test_low_confidence_other_intent_takes_clarification_branch():
    orch = _build_test_orchestrator()
    req = Request(
        message="这个东西感觉不太对劲",
        user_id="stu_clarify",
        conv_id="conv_clarify_1",
        intent=IntentCategory.OTHER,
        intent_group="other",
        urgency=UrgencyLevel.LOW,
        intent_confidence=0.25,
    )
    res = asyncio.run(orch.run(req))

    assert "clarification" in res.graph_trace
    assert "router" not in " ".join(res.graph_trace)
    assert res.agent_type is AgentType.GENERAL
    assert "知识点答疑" in res.response


def test_human_approval_interrupt_and_resume_approve_and_redirect():
    orch = _build_test_orchestrator()

    # 场景 1：触发 interrupt 暂停 → 教研老师批准转人工并附备注
    req1 = Request(
        message="请立刻转人工班主任老师，我要办理分班调整",
        user_id="stu_hitl_1",
        conv_id="conv_hitl_1",
        intent=IntentCategory.HUMAN_HANDOFF,
        intent_group="escalation",
        urgency=UrgencyLevel.CRITICAL,
        intent_confidence=0.98,
        require_human_approval=True,
    )
    paused1 = asyncio.run(orch.run(req1))
    assert paused1.interrupted is True
    assert paused1.interrupt_payload is not None
    assert paused1.interrupt_payload["type"] == "human_approval"
    assert paused1.thread_id

    resumed1 = asyncio.run(
        orch.resume(
            paused1.thread_id,
            {"approved": True, "note": "已安排李老师在 10 分钟内联系学生"},
        )
    )
    assert resumed1.interrupted is False
    assert resumed1.escalated is True
    assert resumed1.primary_agent is AgentType.ESCALATION
    assert "人工教研老师/班主任" in resumed1.response
    assert "已安排李老师在 10 分钟内联系学生" in resumed1.response

    # 场景 2：触发 interrupt 暂停 → 驳回人工升级并重定向至 KnowledgeQAAgent
    req2 = Request(
        message="感觉太难了想找人工老师讲导数",
        user_id="stu_hitl_2",
        conv_id="conv_hitl_2",
        intent=IntentCategory.ESCALATION,
        intent_group="escalation",
        urgency=UrgencyLevel.HIGH,
        intent_confidence=0.88,
        require_human_approval=True,
    )
    paused2 = asyncio.run(orch.run(req2))
    assert paused2.interrupted is True

    resumed2 = asyncio.run(
        orch.resume(
            paused2.thread_id,
            {"approved": False, "redirect_agent": "knowledge_qa", "note": "普通概念疑问，先由知识点答疑解答"},
        )
    )
    assert resumed2.interrupted is False
    assert resumed2.escalated is False
    assert resumed2.primary_agent is AgentType.KNOWLEDGE_QA
    assert "切线的斜率" in resumed2.response


def test_astream_events_yields_node_updates_and_final_result():
    orch = _build_test_orchestrator()
    req = Request(
        message="考研408题型与分值分布是什么？",
        user_id="stu_stream",
        conv_id="conv_stream_1",
        intent=IntentCategory.EXAM_SYLLABUS,
        intent_group="exam_consult",
        urgency=UrgencyLevel.LOW,
        intent_confidence=0.94,
    )

    async def _collect():
        events = []
        async for evt in orch.astream_events(req, use_memory=False, use_rag=False):
            events.append(evt)
        return events

    events = asyncio.run(_collect())
    node_names = [e["node"] for e in events if e.get("event") == "node_update"]
    assert "intent" in node_names
    assert "router" in node_names
    assert "agent_exam_consult" in node_names
    assert "composer" in node_names

    finals = [e for e in events if e.get("event") == "final"]
    assert len(finals) == 1
    assert finals[0]["result"].primary_agent is AgentType.EXAM_CONSULT


def test_deepseek_llm_protocol_config_and_text_extraction():
    assert (
        normalize_deepseek_openai_base_url("https://api.deepseek.com/anthropic")
        == "https://api.deepseek.com/v1"
    )
    assert (
        normalize_deepseek_openai_base_url("https://api.deepseek.com/v1/")
        == "https://api.deepseek.com/v1"
    )

    cfg_anth = resolve_llm_config(
        api_key="sk-test",
        model="deepseek-v4-pro",
        base_url="https://api.deepseek.com/anthropic",
        provider="auto",
    )
    assert cfg_anth.provider == "anthropic"
    assert cfg_anth.base_url == "https://api.deepseek.com/anthropic"

    cfg_openai = resolve_llm_config(
        api_key="sk-test",
        model="deepseek-chat",
        base_url="https://api.deepseek.com/anthropic",
        provider="openai",
    )
    assert cfg_openai.provider == "openai"
    assert cfg_openai.base_url == "https://api.deepseek.com/v1"

    assert extract_langchain_text("简单文本") == "简单文本"
    assert (
        extract_langchain_text(
            [
                {"type": "thinking", "thinking": "内部思考"},
                {"type": "text", "text": "最终回答"},
            ]
        )
        == "最终回答"
    )


def test_monitor_routing_penalties_compatible_with_langgraph():
    orch = _build_test_orchestrator()
    orch.update_routing_penalties({"knowledge_qa_0": 0.45})
    stats = orch.get_stats()
    assert stats["knowledge_qa_0"]["monitor_penalty"] == 0.45
    assert stats["knowledge_qa_0"]["routing_score"] < 0.6


def test_fastapi_langgraph_endpoints_health_mermaid_chat_resume_and_stream():
    from fastapi.testclient import TestClient
    import api.main as api_main

    fake_memory = FakeMemoryManager()
    fake_rag = FakeRagToolManager()
    orch = _build_test_orchestrator(memory_manager=fake_memory, rag_tool_manager=fake_rag)

    async def fake_recognize(message: str, history=None):
        if "转人工" in message:
            return IntentResult(
                intent=IntentCategory.HUMAN_HANDOFF,
                confidence=0.98,
                urgency=UrgencyLevel.CRITICAL,
                intent_group="escalation",
                entities={},
                reasoning="mock",
                latency_ms=1.0,
            )
        return IntentResult(
            intent=IntentCategory.CONCEPT_EXPLAIN,
            confidence=0.92,
            urgency=UrgencyLevel.LOW,
            intent_group="knowledge_qa",
            entities={"subject": ["高等数学"], "topic": ["导数"]},
            reasoning="mock",
            latency_ms=1.0,
        )

    orch._intent_recognizer.recognize = fake_recognize  # type: ignore[method-assign]

    old_orch, old_mem, old_tm = api_main._orchestrator, api_main._memory, api_main._tool_manager
    api_main._orchestrator = orch
    api_main._memory = fake_memory
    api_main._tool_manager = fake_rag
    try:
        client = TestClient(api_main.app, raise_server_exceptions=True)

        health_res = client.get("/health")
        assert health_res.status_code == 200
        assert health_res.json()["orchestration"] == "langgraph"

        mermaid_res = client.get("/graph/mermaid")
        assert mermaid_res.status_code == 200
        mermaid_body = mermaid_res.json()
        assert mermaid_body["engine"] == "langgraph"
        assert "agent_knowledge_qa" in mermaid_body["nodes"]
        assert "human_approval" in mermaid_body["mermaid"]

        chat_res = client.post(
            "/chat",
            json={"message": "什么是导数的几何意义？", "user_id": "stu_api", "conv_id": "conv_api_1"},
        )
        assert chat_res.status_code == 200
        chat_body = chat_res.json()
        assert chat_body["primary_agent"] == "knowledge_qa"
        assert chat_body["knowledge_used"] is True
        assert chat_body["knowledge_layer"] == "textbook"
        assert "composer" in chat_body["graph_trace"]

        pause_res = client.post(
            "/chat",
            json={
                "message": "立刻转人工班主任老师",
                "user_id": "stu_api",
                "conv_id": "conv_api_2",
                "require_human_approval": True,
            },
        )
        assert pause_res.status_code == 200
        pause_body = pause_res.json()
        assert pause_body["interrupted"] is True
        assert pause_body["thread_id"]

        resume_res = client.post(
            "/chat/resume",
            json={
                "thread_id": pause_body["thread_id"],
                "approved": True,
                "note": "班主任已接单",
            },
        )
        assert resume_res.status_code == 200
        resume_body = resume_res.json()
        assert resume_body["interrupted"] is False
        assert resume_body["escalated"] is True
        assert "班主任已接单" in resume_body["response"]

        stream_res = client.post(
            "/chat/stream",
            json={"message": "什么是导数？", "user_id": "stu_api", "conv_id": "conv_api_3"},
        )
        assert stream_res.status_code == 200
        assert "text/event-stream" in stream_res.headers["content-type"]
        assert '"event": "node_update"' in stream_res.text
        assert '"event": "final"' in stream_res.text
    finally:
        api_main._orchestrator = old_orch
        api_main._memory = old_mem
        api_main._tool_manager = old_tm

