import asyncio
import pathlib

from agents.agent_orchestrator import (
    AgentOrchestrator,
    AgentProfile,
    AgentResponse,
    AgentType,
    CourseRecommendAgent,
    EscalationAgent,
    ExamConsultAgent,
    GeneralAgent,
    HomeworkTutorAgent,
    KnowledgeQAAgent,
    Request,
    ResponseComposer,
    RoutingDecision,
    StudyPlanAgent,
    build_shared_rag_tools,
)
from api.main import _preferred_knowledge_layer, _should_use_knowledge
from core.intent_recognizer import IntentCategory, IntentRecognizer, UrgencyLevel
from core.skill_loader import SkillManager
from evaluation.evaluator import DEFAULT_DIALOG_CASES, DEFAULT_INTENT_CASES, QualityScores
from mcp.knowledge_base import KnowledgeBase
from mcp.tool_manager import CircuitState, MCPToolManager, Tool


class FakeClient:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

        class Messages:
            async def create(inner, **kwargs):
                self.calls.append(kwargs)
                if self.error:
                    raise self.error
                return self.response

        self.messages = Messages()


def make_request(**kwargs):
    values = {
        "message": "我高数导数总做错，先帮我讲一下导数几何意义，再给我安排一个两周每天2小时的提分计划",
        "user_id": "stu_01",
        "conv_id": "conv_edu_1",
        "intent": IntentCategory.CONCEPT_EXPLAIN,
        "intent_group": "knowledge_qa",
        "urgency": UrgencyLevel.LOW,
        "intent_confidence": 0.92,
        "entities": {
            "subject": ["高数"],
            "topic": ["导数"],
            "timeframe": ["两周", "每天2小时"],
        },
    }
    values.update(kwargs)
    return Request(**values)


def test_all_seven_education_agent_profiles_are_distinct():
    agent_classes = [
        GeneralAgent,
        KnowledgeQAAgent,
        HomeworkTutorAgent,
        StudyPlanAgent,
        ExamConsultAgent,
        CourseRecommendAgent,
        EscalationAgent,
    ]
    roles = set()
    for cls in agent_classes:
        assert isinstance(cls.profile, AgentProfile)
        roles.add(cls.profile.role)
        assert "search_knowledge_base" in cls.profile.tool_scope
    assert len(roles) == 7
    assert KnowledgeQAAgent.profile.temperature < GeneralAgent.profile.temperature
    assert "lookup_concept_card" in KnowledgeQAAgent.profile.tool_scope
    assert "decompose_homework_problem" in HomeworkTutorAgent.profile.tool_scope
    assert "generate_study_schedule" in StudyPlanAgent.profile.tool_scope
    assert "query_exam_blueprint" in ExamConsultAgent.profile.tool_scope
    assert "match_courses" in CourseRecommendAgent.profile.tool_scope


def test_domain_agents_build_distinct_education_role_packets():
    req = make_request()
    qa_packet = KnowledgeQAAgent(FakeClient(), "test-model")._build_role_packet(req)
    hw_packet = HomeworkTutorAgent(FakeClient(), "test-model")._build_role_packet(req)
    plan_packet = StudyPlanAgent(FakeClient(), "test-model")._build_role_packet(req)
    exam_packet = ExamConsultAgent(FakeClient(), "test-model")._build_role_packet(req)
    course_packet = CourseRecommendAgent(FakeClient(), "test-model")._build_role_packet(req)

    assert "qa_fields" in qa_packet and "textbook" in qa_packet
    assert "tutoring_fields" in hw_packet and "socratic_step_by_step" in hw_packet
    assert "planning_fields" in plan_packet
    assert "exam_fields" in exam_packet and "exam_guide" in exam_packet
    assert "course_fields" in course_packet and "course_catalog" in course_packet


def test_agent_tool_scopes_are_real_and_isolated():
    tool_sets = {
        "general": set(GeneralAgent(FakeClient(), "test-model").get_tools()),
        "knowledge_qa": set(KnowledgeQAAgent(FakeClient(), "test-model").get_tools()),
        "homework_tutor": set(HomeworkTutorAgent(FakeClient(), "test-model").get_tools()),
        "study_plan": set(StudyPlanAgent(FakeClient(), "test-model").get_tools()),
        "exam_consult": set(ExamConsultAgent(FakeClient(), "test-model").get_tools()),
        "course_recommend": set(CourseRecommendAgent(FakeClient(), "test-model").get_tools()),
        "escalation": set(EscalationAgent(FakeClient(), "test-model").get_tools()),
    }

    assert tool_sets["general"] == {"inspect_request_context", "suggest_learning_fields"}
    assert tool_sets["knowledge_qa"] == {"lookup_concept_card", "build_concept_comparison"}
    assert tool_sets["homework_tutor"] == {"decompose_homework_problem", "diagnose_student_mistake"}
    assert tool_sets["study_plan"] == {"generate_study_schedule", "calculate_review_intervals"}
    assert tool_sets["exam_consult"] == {"query_exam_blueprint", "estimate_prep_roadmap"}
    assert tool_sets["course_recommend"] == {"match_courses", "build_learning_path"}
    assert tool_sets["escalation"] == {"create_handoff_summary"}

    # 验证各角色专职工具互不重叠
    all_names = [name for names in tool_sets.values() for name in names]
    assert len(all_names) == len(set(all_names))


def test_shared_layered_rag_tool_is_available_to_all_agents():
    captured = {}

    class RagManager:
        async def search_with_rewrite(self, tool_name, query, top_k=5, layer=None, subject=None):
            captured.update({"tool_name": tool_name, "query": query, "top_k": top_k, "layer": layer, "subject": subject})
            return type(
                "Result",
                (),
                {
                    "success": True,
                    "data": [{"title": "导数的几何意义与极值判定", "layer": "textbook", "content": "切线斜率"}],
                    "reranked": True,
                    "rewritten_queries": [query, "导数 切线斜率 极值"],
                },
            )()

    shared = build_shared_rag_tools(RagManager())
    agents = [
        GeneralAgent(FakeClient(), "test-model"),
        KnowledgeQAAgent(FakeClient(), "test-model"),
        HomeworkTutorAgent(FakeClient(), "test-model"),
        StudyPlanAgent(FakeClient(), "test-model"),
        ExamConsultAgent(FakeClient(), "test-model"),
        CourseRecommendAgent(FakeClient(), "test-model"),
        EscalationAgent(FakeClient(), "test-model"),
    ]
    for agent in agents:
        agent.set_shared_tools(shared)
        assert "search_knowledge_base" in agent.get_tools()

    res = asyncio.run(
        shared["search_knowledge_base"].handler(
            make_request(),
            {"query": "导数几何意义", "top_k": 3, "layer": "textbook", "subject": "高等数学"},
        )
    )
    assert res["success"] is True
    assert res["reranked"] is True
    assert captured["layer"] == "textbook"
    assert captured["subject"] == "高等数学"


def test_education_tools_return_structured_deterministic_outputs():
    req = make_request()

    card = KnowledgeQAAgent(FakeClient(), "m").get_tools()["lookup_concept_card"].handler(req, {"concept": "导数"})
    assert card["found"] is True and card["subject"] == "高等数学"

    decomp = HomeworkTutorAgent(FakeClient(), "m").get_tools()["decompose_homework_problem"].handler(
        req, {"problem_summary": "求 x*ln(x) 极值", "hint_level": 1}
    )
    assert decomp["direct_answer_allowed"] is False and decomp["hint_level"] == 1

    diag = HomeworkTutorAgent(FakeClient(), "m").get_tools()["diagnose_student_mistake"].handler(
        req, {"mistake_type": "boundary", "student_step": "未检查 x>0 定义域"}
    )
    assert "边界" in diag["diagnosis_label"]

    sched = StudyPlanAgent(FakeClient(), "m").get_tools()["generate_study_schedule"].handler(
        req, {"days": 14, "daily_hours": 2, "subject": "高等数学", "weak_topics": "导数,积分"}
    )
    assert sched["total_hours"] == 28.0 and len(sched["phases"]) == 3

    ebbinghaus = StudyPlanAgent(FakeClient(), "m").get_tools()["calculate_review_intervals"].handler(
        req, {"topic": "导数极值", "total_days": 30}
    )
    assert [c["day"] for c in ebbinghaus["ebbinghaus_checkpoints"]] == [1, 2, 4, 7, 15, 30]

    bp = ExamConsultAgent(FakeClient(), "m").get_tools()["query_exam_blueprint"].handler(req, {"exam_type": "408"})
    assert bp["found"] is True and bp["full_score"] == 150 and bp["subjects"]["数据结构"] == 45

    courses = CourseRecommendAgent(FakeClient(), "m").get_tools()["match_courses"].handler(
        req, {"subject": "数据结构与算法", "level": "零基础", "goal": "大一"}
    )
    assert courses["matched_count"] >= 1
    assert any(c["course_id"] == "CS-101" for c in courses["courses"])


def test_escalation_agent_is_non_llm_handoff_node():
    client = FakeClient()
    agent = EscalationAgent(client, "test-model")
    result = asyncio.run(
        agent.handle(
            make_request(
                message="学习压力大，请转人工班主任老师",
                intent=IntentCategory.HUMAN_HANDOFF,
                urgency=UrgencyLevel.CRITICAL,
            )
        )
    )
    assert result.success is True
    assert result.escalate is True
    assert "人工教研老师/班主任" in result.content
    assert client.calls == []


def test_composite_education_requests_trigger_multi_agent_collaboration():
    orchestrator = AgentOrchestrator.__new__(AgentOrchestrator)
    orchestrator._pool = {
        AgentType.GENERAL: [object()],
        AgentType.KNOWLEDGE_QA: [object()],
        AgentType.HOMEWORK_TUTOR: [object()],
        AgentType.STUDY_PLAN: [object()],
        AgentType.EXAM_CONSULT: [object()],
        AgentType.COURSE_RECOMMEND: [object()],
        AgentType.ESCALATION: [object()],
    }

    # 复合场景 1：知识点答疑 + 学习计划
    d1 = orchestrator._route_decision(make_request())
    assert d1.primary_agent is AgentType.KNOWLEDGE_QA
    assert AgentType.STUDY_PLAN in d1.supporting_agents
    assert d1.multi_agent is True

    # 复合场景 2：考纲咨询 + 课程推荐
    d2 = orchestrator._route_decision(
        make_request(
            message="考研408考纲有哪些高频考点？顺便推荐一门适合零基础的网课",
            intent=IntentCategory.EXAM_SYLLABUS,
            intent_group="exam_consult",
            entities={"exam_type": ["考研408"], "grade_level": ["零基础"]},
        )
    )
    assert d2.primary_agent is AgentType.EXAM_CONSULT
    assert AgentType.COURSE_RECOMMEND in d2.supporting_agents
    assert d2.multi_agent is True


def test_composer_fallback_preserves_primary_and_supporting_results():
    composer = ResponseComposer(FakeClient(error=RuntimeError("provider down")), "test-model")
    req = make_request()
    responses = [
        AgentResponse(AgentType.KNOWLEDGE_QA, "导数几何意义是曲线在该点的切线斜率。", True),
        AgentResponse(AgentType.STUDY_PLAN, "建议分 3 个阶段执行两周每天 2 小时复习计划。", True),
    ]
    content = asyncio.run(composer.compose(req, responses))
    assert content.startswith("导数几何意义是曲线在该点的切线斜率。")
    assert "补充建议" in content
    assert "两周" in content


def test_tool_input_validation_and_round_trip():
    agent = ExamConsultAgent(FakeClient(), "test-model")
    spec = agent.get_tools()["query_exam_blueprint"]
    try:
        agent._validate_tool_input(spec, {"exam_type": "408", "extra": "bad"})
    except ValueError as exc:
        assert "不允许的工具参数" in str(exc)
    else:
        raise AssertionError("unknown tool fields should be rejected")

    class ToolUseBlock:
        type = "tool_use"
        id = "toolu_edu_1"
        name = "query_exam_blueprint"
        input = {"exam_type": "考研408"}

    class TextBlock:
        type = "text"
        text = "考研 408 满分 150 分，包含数据结构、计组、操作系统和计算机网络。"

    class ToolClient:
        def __init__(self):
            self.calls = []
            self.responses = [
                type("Response", (), {"content": [ToolUseBlock()]})(),
                type("Response", (), {"content": [TextBlock()]})(),
            ]

        class Messages:
            def __init__(self, owner):
                self.owner = owner

            async def create(self, **kwargs):
                self.owner.calls.append(kwargs)
                return self.owner.responses.pop(0)

        @property
        def messages(self):
            return self.Messages(self)

    client = ToolClient()
    exam_agent = ExamConsultAgent(client, "test-model")
    response = asyncio.run(exam_agent.handle(make_request(message="考研408考哪些科目？", intent=IntentCategory.EXAM_SYLLABUS)))
    assert response.success is True
    assert response.tools_used == ["query_exam_blueprint"]
    assert len(response.tool_traces) == 1
    assert response.tool_traces[0]["success"] is True


def test_intent_recognizer_pattern_and_education_entity_extraction():
    recognizer = IntentRecognizer(api_key="dummy-key")
    entities = recognizer._extract_entities("我是高二学生，准备高考，每天2小时想在两周内补弱导数和电磁感应，零基础入门")
    assert "高二" in entities["grade_level"]
    assert "高考" in entities["exam_type"]
    assert "导数" in entities["topic"] and "电磁感应" in entities["topic"]
    assert "零基础" in entities["difficulty"]
    assert entities["timeframe"]

    pat = recognizer._pattern_recognize("我这道概率题算出来是1/3但答案不对，帮我看看哪一步错了")
    assert pat["intent"] is IntentCategory.ERROR_DIAGNOSIS


def test_intent_gated_rag_and_layer_routing():
    assert _should_use_knowledge("你好", intent=IntentCategory.GREETING) is False
    assert _should_use_knowledge("转人工老师", intent=IntentCategory.HUMAN_HANDOFF) is False
    assert _should_use_knowledge("什么是导数的几何意义？", intent=IntentCategory.CONCEPT_EXPLAIN) is True
    assert _preferred_knowledge_layer(IntentCategory.CONCEPT_EXPLAIN) == "textbook"
    assert _preferred_knowledge_layer(IntentCategory.ERROR_DIAGNOSIS) == "homework_bank"
    assert _preferred_knowledge_layer(IntentCategory.EXAM_SYLLABUS) == "exam_guide"
    assert _preferred_knowledge_layer(IntentCategory.COURSE_MATCHING) == "course_catalog"


def test_six_education_dynamic_skills_load_and_match():
    skills_dir = pathlib.Path(__file__).resolve().parent.parent / "skills"
    manager = SkillManager(str(skills_dir))
    skills = manager.load()
    assert len(skills) == 6
    assert manager.errors == []

    qa_prompt = manager.prompt_for("什么是导数的几何意义？", "knowledge_qa")
    assert "知识点答疑教学规范" in qa_prompt

    hw_prompt = manager.prompt_for("这道作业题我没思路，帮我提示一下", "homework_tutor")
    assert "苏格拉底作业辅导规范" in hw_prompt

    plan_prompt = manager.prompt_for("帮我按艾宾浩斯制定两周复习计划", "study_plan")
    assert "个性化学习计划编排规范" in plan_prompt


def test_rrf_fusion_and_circuit_breaker_fallback():
    vec_hits = [
        {"title": "A", "layer": "textbook", "content": "导数定义", "score": 0.9},
        {"title": "B", "layer": "textbook", "content": "积分定义", "score": 0.8},
    ]
    lex_hits = [
        {"title": "B", "layer": "textbook", "content": "积分定义", "score": 0.95},
        {"title": "C", "layer": "exam_guide", "content": "408考纲", "score": 0.85},
    ]
    fused = KnowledgeBase._rrf_fuse(vec_hits, lex_hits, top_k=3)
    assert fused[0]["title"] == "B"
    assert set(fused[0]["recall_paths"]) == {"vector", "lexical"}

    tm = MCPToolManager(api_key="dummy")

    async def failing_handler(params, ctx):
        raise RuntimeError("chroma timeout")

    tm.register(
        Tool(
            name="flaky_kb",
            description="test",
            handler=failing_handler,
            schema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            fallback=lambda params, ctx, err: [{"fallback": True, "error": err}],
        )
    )
    for _ in range(5):
        res = asyncio.run(tm.call("flaky_kb", {"query": "408"}))
        assert res.success is True and res.data[0]["fallback"] is True
    assert tm._tools["flaky_kb"].breaker.state is CircuitState.OPEN


def test_builtin_120_case_education_eval_dataset():
    assert len(DEFAULT_INTENT_CASES) == 100
    assert len(DEFAULT_DIALOG_CASES) == 20
    assert len(DEFAULT_INTENT_CASES) + len(DEFAULT_DIALOG_CASES) == 120

    valid_intents = {c.value for c in IntentCategory}
    for case in DEFAULT_INTENT_CASES:
        assert case.expected_intent in valid_intents

    q = QualityScores(relevance=0.88, accuracy=0.84, completeness=0.82, helpfulness=0.86)
    assert q.score_5 == 4.25
