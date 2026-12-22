"""
记忆冲突消解专项单元测试：
  1. Redis 学生学情画像：Pydantic StudentProfile 固定 Schema、单值非空安全覆盖、
     列表归一化去重、weak_points ↔ mastered_topics 双向互斥状态迁移；
  2. Milvus 情景记忆：is_active / valid_to 软失效 Schema、_compress 一次产出 summary + atomic_facts、
     低相似度直通 ADD（省 LLM）、高相似批量 1 次 LLM 裁决（ADD / UPDATE / DELETE / NOOP）、
     软失效保留历史轨迹但线上召回隔离、LLM 异常/幻觉 target_id 兜底与离线内存降级。
"""
from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List

from pymilvus import DataType

from core.embedding import EmbeddingService
from memory.conversation_memory import (
    MemoryManager,
    MsgRole,
    StudentProfile,
    merge_student_profile,
)
from tests.test_milvus_migration import FakeMilvusClient, FakeRedis


class _FakeTextBlock:
    def __init__(self, text: str):
        self.type = "text"
        self.text = text


def _make_resp(text: str):
    return type("Resp", (), {"content": [_FakeTextBlock(text)]})()


def test_student_profile_schema_coercion_and_unknown_field_filtering():
    profile = StudentProfile.model_validate({
        "grade_level": "  大三  ",
        "target_exam": ["考研数学一"],
        "subjects": "高等数学，线性代数、概率论",
        "weak_points": ["分部积分", "", "  三角代换  "],
        "mastered_topics": None,
        "available_time": "每天2小时",
        "learning_preferences": "喜欢类比讲解,分步启发",
        "hallucinated_extra_key": "should_be_ignored",
    })
    dumped = profile.model_dump()
    assert "hallucinated_extra_key" not in dumped
    assert dumped["grade_level"] == "大三"
    assert dumped["target_exam"] == "考研数学一"
    assert dumped["subjects"] == ["高等数学", "线性代数", "概率论"]
    assert dumped["weak_points"] == ["分部积分", "三角代换"]
    assert dumped["mastered_topics"] == []
    assert dumped["learning_preferences"] == ["喜欢类比讲解", "分步启发"]


def test_merge_student_profile_prevents_field_loss_and_resolves_mutual_exclusion():
    old = {
        "grade_level": "大三",
        "target_exam": "考研数学二",
        "subjects": ["高等数学", "数据结构"],
        "weak_points": ["分部积分", "动态规划"],
        "mastered_topics": ["导数几何意义"],
        "available_time": "每天2小时",
        "learning_preferences": ["喜欢类比讲解"],
    }

    # 1) 增量更新：改考数一、学会分部积分；未提及 grade_level / available_time 且返回占位词 "未知" 不应冲掉旧值
    merged1 = merge_student_profile(
        old,
        {
            "grade_level": "",
            "target_exam": "考研数学一",
            "available_time": "未知",
            "subjects": ["高等数学", "线性代数"],
            "weak_points": [],
            "mastered_topics": ["分部积分"],
            "extra_noise": "ignored",
        },
        conv_id="conv_2",
    )
    assert merged1["grade_level"] == "大三"
    assert merged1["available_time"] == "每天2小时"
    assert merged1["target_exam"] == "考研数学一"
    assert merged1["subjects"] == ["高等数学", "数据结构", "线性代数"]
    assert "分部积分" in merged1["mastered_topics"]
    assert "分部积分" not in merged1["weak_points"]
    assert "动态规划" in merged1["weak_points"]
    assert "extra_noise" not in merged1

    # 2) 状态回退：原本掌握的「导数几何意义」再次卡壳，应从 mastered_topics 迁回 weak_points
    merged2 = merge_student_profile(
        merged1,
        {
            "weak_points": ["导数几何意义", "泰勒展开"],
            "mastered_topics": [],
        },
        conv_id="conv_3",
    )
    assert "导数几何意义" in merged2["weak_points"]
    assert "导数几何意义" not in merged2["mastered_topics"]
    assert "泰勒展开" in merged2["weak_points"]

    # 3) 同一轮在两边同时吐出全新词时，兜底清洗保证两者交集严格为空（保守归入 weak_points）
    merged3 = merge_student_profile(
        merged2,
        {
            "weak_points": ["矩阵求逆"],
            "mastered_topics": ["矩阵求逆"],
        },
    )
    assert "矩阵求逆" in merged3["weak_points"]
    assert "矩阵求逆" not in merged3["mastered_topics"]


def test_redis_update_profile_end_to_end_incremental_conflict_resolution():
    fake_milvus = FakeMilvusClient()
    fake_redis = FakeRedis()
    embedding = EmbeddingService(api_key="", dim=128)

    responses = [
        # 第 1 轮：建立初始画像
        json.dumps(
            {
                "grade_level": "大三",
                "target_exam": "考研数学二",
                "subjects": ["高等数学"],
                "weak_points": ["分部积分", "定积分换元"],
                "mastered_topics": ["导数几何意义"],
                "available_time": "每晚2小时",
                "learning_preferences": ["喜欢生活类比"],
            },
            ensure_ascii=False,
        ),
        # 第 2 轮：仅返回增量变更（改考数一 + 学会分部积分），故意省略旧字段并夹带脏字段
        json.dumps(
            {
                "target_exam": "考研数学一",
                "mastered_topics": ["分部积分"],
                "unexpected_key": 123,
            },
            ensure_ascii=False,
        ),
    ]

    class _ScriptedAnthropic:
        def __init__(self):
            self.idx = 0
            self.prompts: List[str] = []

            class _Messages:
                async def create(inner, **kwargs):
                    self.prompts.append(kwargs["messages"][0]["content"])
                    text = responses[min(self.idx, len(responses) - 1)]
                    self.idx += 1
                    return _make_resp(text)

            self.messages = _Messages()

    async def _run():
        mem = MemoryManager(
            redis_client=fake_redis,
            milvus_client=fake_milvus,
            embedding_service=embedding,
            api_key="dummy",
        )
        mem._client = _ScriptedAnthropic()

        await mem.add_message("stu_1", "c1", MsgRole.USER, "我大三，准备考考研数学二，分部积分老出错")
        await mem.update_profile("stu_1", "c1")

        ctx1 = await mem.get_context("stu_1", "c1")
        assert ctx1.user_profile["target_exam"] == "考研数学二"
        assert "分部积分" in ctx1.user_profile["weak_points"]

        await mem.add_message("stu_1", "c1", MsgRole.USER, "我改考考研数学一了，而且刚才分部积分已经彻底懂了")
        await mem.update_profile("stu_1", "c1")

        ctx2 = await mem.get_context("stu_1", "c1")
        profile = ctx2.user_profile
        assert profile["target_exam"] == "考研数学一"
        assert profile["grade_level"] == "大三"
        assert profile["available_time"] == "每晚2小时"
        assert "分部积分" in profile["mastered_topics"]
        assert "分部积分" not in profile["weak_points"]
        assert "定积分换元" in profile["weak_points"]
        assert "unexpected_key" not in profile

    asyncio.run(_run())


def test_milvus_episodic_conflict_pipeline_add_update_delete_noop_and_soft_invalidate():
    fake_milvus = FakeMilvusClient()
    fake_redis = FakeRedis()
    embedding = EmbeddingService(api_key="", dim=128)

    class _ConflictJudgeAnthropic:
        def __init__(self):
            self.calls: List[str] = []

            class _Messages:
                async def create(inner, **kwargs):
                    prompt = kwargs["messages"][0]["content"]
                    self.calls.append(prompt)
                    # 解析批量裁决输入，按新事实语义返回 UPDATE / DELETE / NOOP
                    s, e = prompt.find("["), prompt.rfind("]") + 1
                    # 注意 prompt 末尾也有返回格式示例，截取 "输入数据：" 之后的 JSON
                    marker = "输入数据：\n"
                    pos = prompt.find(marker)
                    end_marker = "\n\n返回格式"
                    end_pos = prompt.find(end_marker)
                    batch = json.loads(prompt[pos + len(marker) : end_pos])

                    decisions = []
                    for item in batch:
                        fidx = item["fact_index"]
                        new_fact = item["new_fact"]
                        top_old = item["candidate_old_memories"][0]
                        if "改考考研数学一" in new_fact:
                            decisions.append({
                                "fact_index": fidx,
                                "action": "UPDATE",
                                "target_id": top_old["id"],
                                "merged_fact": "学生目标考试已更新为考研数学一",
                            })
                        elif "放弃报考英语六级" in new_fact:
                            decisions.append({
                                "fact_index": fidx,
                                "action": "DELETE",
                                "target_id": top_old["id"],
                            })
                        elif "每天晚上复习2小时" in new_fact:
                            decisions.append({
                                "fact_index": fidx,
                                "action": "NOOP",
                                "target_id": top_old["id"],
                            })
                        else:
                            decisions.append({"fact_index": fidx, "action": "ADD"})
                    return _make_resp(json.dumps(decisions, ensure_ascii=False))

            self.messages = _Messages()

    async def _run():
        mem = MemoryManager(
            redis_client=fake_redis,
            milvus_client=fake_milvus,
            embedding_service=embedding,
            api_key="dummy",
            conflict_sim_threshold=0.35,  # 适配离线 hash embedding 相似度尺度
        )
        llm = _ConflictJudgeAnthropic()
        mem._client = llm

        # 1) 验证 Milvus Schema 已包含 is_active 与 valid_to 生命周期字段
        schema = fake_milvus.collections[mem.episodic_collection]["schema"]
        field_map = {f.name: f for f in schema.fields}
        assert field_map["is_active"].dtype == DataType.BOOL
        assert field_map["valid_to"].dtype == DataType.VARCHAR
        assert mem._has_lifecycle_fields is True

        # 2) 首次写入 3 条完全不同的原子事实 → 库空直通 ADD，0 次裁决 LLM 调用
        stats1 = await mem._store_episodic(
            "stu_conflict",
            "conv_a",
            "首轮对话原文",
            "首轮摘要",
            atomic_facts=[
                "学生目标考试是考研数学二",
                "学生计划报考英语六级考试",
                "学生每天晚上复习2小时",
            ],
        )
        assert stats1 == {"ADD": 3, "UPDATE": 0, "DELETE": 0, "NOOP": 0}
        assert len(llm.calls) == 0

        # 3) 第二次写入：包含 1 条 UPDATE + 1 条 DELETE + 1 条 NOOP + 1 条全新低相似度 ADD
        stats2 = await mem._store_episodic(
            "stu_conflict",
            "conv_b",
            "二轮对话原文",
            "二轮摘要",
            atomic_facts=[
                "学生目标考试改考考研数学一",
                "学生决定放弃报考英语六级考试",
                "学生每天晚上复习2小时",
                "操作系统虚拟内存分页置换算法",  # 与已有事实完全无关，应直通 ADD
            ],
        )
        assert stats2["UPDATE"] == 1
        assert stats2["DELETE"] == 1
        assert stats2["NOOP"] == 1
        assert stats2["ADD"] == 1
        # 验证批量打包优化：多条高相似冲突事实合并为仅 1 次 LLM 裁决调用
        assert len(llm.calls) == 1

        # 4) 验证线上检索（仅活跃记忆）：不会召回已软失效的「考研数学二」和「英语六级」
        active_records = await mem.list_episodic_records("stu_conflict", include_inactive=False)
        active_texts = [r["summary"] for r in active_records]
        assert any("考研数学一" in t for t in active_texts)
        assert any("虚拟内存" in t for t in active_texts)
        assert not any("考研数学二" in t for t in active_texts)
        assert not any("英语六级" in t for t in active_texts)

        ctx = await mem.get_context("stu_conflict", "conv_b", query="目标考试考研数学")
        assert any("考研数学一" in h for h in ctx.relevant_history)
        assert not any("考研数学二" in h for h in ctx.relevant_history)

        # 5) 验证软失效审计轨迹完整保留（include_inactive=True 可见已失效旧记录及 valid_to）
        all_records = await mem.list_episodic_records("stu_conflict", include_inactive=True)
        inactive = [r for r in all_records if not r["is_active"]]
        assert len(inactive) == 2
        assert all(bool(r["valid_to"]) for r in inactive)

    asyncio.run(_run())


def test_compress_single_llm_extracts_summary_and_atomic_facts_and_handles_fallback():
    fake_milvus = FakeMilvusClient()
    fake_redis = FakeRedis()
    embedding = EmbeddingService(api_key="", dim=128)

    class _CompressAnthropic:
        def __init__(self):
            self.call_count = 0

            class _Messages:
                async def create(inner, **kwargs):
                    self.call_count += 1
                    prompt = kwargs["messages"][0]["content"]
                    if "记忆提炼器" in prompt:
                        return _make_resp(
                            json.dumps(
                                {
                                    "summary": "学生正在准备考研408，已理解TCP三次握手，但四次挥手TIME-WAIT易混淆。",
                                    "atomic_facts": [
                                        "学生的目标考试是考研408",
                                        "学生已掌握TCP三次握手流程",
                                        "学生对TCP四次挥手TIME-WAIT状态容易混淆",
                                        "谢谢",  # 寒暄应被清洗过滤
                                    ],
                                },
                                ensure_ascii=False,
                            )
                        )
                    return _make_resp("合并摘要")

            self.messages = _Messages()

    async def _run():
        mem = MemoryManager(
            redis_client=fake_redis,
            milvus_client=fake_milvus,
            embedding_service=embedding,
            api_key="dummy",
        )
        mem._client = _CompressAnthropic()

        # 写入 15 条消息触发 _compress()
        for i in range(15):
            role = MsgRole.USER if i % 2 == 0 else MsgRole.ASSISTANT
            await mem.add_message("stu_cmp", "conv_cmp", role, f"第 {i + 1} 条讨论 TCP 握手与考研408 复习")

        # 工作记忆应压缩到保留最近 5 条，Redis summary 存连贯摘要，Milvus 存 3 条有效原子事实
        recent = await mem._get_working_memory("stu_cmp", "conv_cmp")
        assert len(recent) == 5

        summary = await fake_redis.get(mem._summary_key("stu_cmp", "conv_cmp"))
        assert "TCP三次握手" in summary

        active = await mem.list_episodic_records("stu_cmp", include_inactive=False)
        assert len(active) == 3
        assert all(r["summary"] != "谢谢" for r in active)

    asyncio.run(_run())


def test_episodic_conflict_guardrails_invalid_target_id_and_offline_fallback():
    fake_redis = FakeRedis()
    embedding = EmbeddingService(api_key="", dim=128)

    class _BrokenOrHallucinatingAnthropic:
        def __init__(self, mode: str):
            self.mode = mode

            class _Messages:
                async def create(inner, **kwargs):
                    if self.mode == "hallucinate_id":
                        return _make_resp(
                            json.dumps(
                                [{"fact_index": 0, "action": "DELETE", "target_id": "non_existent_id"}],
                                ensure_ascii=False,
                            )
                        )
                    raise RuntimeError("LLM unavailable")

            self.messages = _Messages()

    async def _run():
        # 离线内存降级模式（milvus_uri=""）
        mem = MemoryManager(
            milvus_uri="",
            redis_client=fake_redis,
            embedding_service=embedding,
            api_key="dummy",
            conflict_sim_threshold=0.35,
        )
        assert mem._use_milvus is False

        await mem._store_episodic(
            "stu_off", "c1", "原文", "摘要", atomic_facts=["学生备考考研数学二"]
        )

        # 1) LLM 幻觉伪造 target_id 时，绝不能误删已有活跃记录
        mem._client = _BrokenOrHallucinatingAnthropic("hallucinate_id")
        stats_hal = await mem._store_episodic(
            "stu_off", "c1", "原文", "摘要", atomic_facts=["学生备考考研数学二"]
        )
        assert stats_hal["DELETE"] == 0
        active = await mem.list_episodic_records("stu_off", include_inactive=False)
        assert len(active) == 1

        # 2) LLM 故障时走确定性去重兜底：完全重复走 NOOP，新内容走 ADD
        mem._client = _BrokenOrHallucinatingAnthropic("error")
        stats_dup = await mem._store_episodic(
            "stu_off",
            "c1",
            "原文",
            "摘要",
            atomic_facts=["学生备考考研数学二", "学生线性代数特征值求解薄弱"],
        )
        assert stats_dup["NOOP"] == 1
        assert stats_dup["ADD"] == 1
        active2 = await mem.list_episodic_records("stu_off", include_inactive=False)
        assert len(active2) == 2

    asyncio.run(_run())
