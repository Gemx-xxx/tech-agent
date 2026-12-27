"""
知路教育辅导平台 —— 端到端意图识别与结构化参数提取

三路融合策略：
  1. LLM Few-shot 语义理解（权重 70%）—— 理解学生复杂/口语化提问及上下文
  2. Embedding 向量相似度（权重 20%）—— 快速匹配教育高频表达
  3. 规则/关键词模式匹配（权重 10%）—— 零延迟兜底与细粒度意图修正

并结合规则引擎抽取教育结构化参数：
  subject（学科）、grade_level（学段/年级）、exam_type（目标考试）、
  timeframe（时间周期）、topic（知识点）、difficulty（难度/基础水平）。
"""
import asyncio
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from anthropic import AsyncAnthropic

from core.embedding import EmbeddingService
from core.llm_utils import extract_text_content

logger = logging.getLogger(__name__)


class IntentCategory(Enum):
    # ── 五大教育核心场景（大类 + 细粒度子意图）────────────────────────────────
    KNOWLEDGE_QA       = "knowledge_qa"        # 知识点答疑（大类）
    CONCEPT_EXPLAIN    = "concept_explain"     # 概念/原理解析
    FORMULA_DERIVATION = "formula_derivation"  # 公式推导与对比辨析

    HOMEWORK_TUTOR     = "homework_tutor"      # 作业辅导（大类）
    PROBLEM_SOLVING    = "problem_solving"     # 题目分步引导与求解
    ERROR_DIAGNOSIS    = "error_diagnosis"     # 错题诊断与步骤批改

    STUDY_PLAN         = "study_plan"          # 学习计划（大类）
    SCHEDULE_PLANNING  = "schedule_planning"   # 阶段/周/日学习规划
    WEAKNESS_REVIEW    = "weakness_review"     # 薄弱知识点巩固与复习安排

    EXAM_CONSULT       = "exam_consult"        # 考试咨询（大类）
    EXAM_SYLLABUS      = "exam_syllabus"       # 考纲/题型/高频考点咨询
    EXAM_STRATEGY      = "exam_strategy"       # 备考策略/时间线/冲刺建议

    COURSE_RECOMMEND   = "course_recommend"    # 课程推荐（大类）
    COURSE_MATCHING    = "course_matching"     # 按基础/目标选课匹配
    LEARNING_PATH      = "learning_path"       # 体系化课程进阶路线

    # ── 通用交互与教务升级 ────────────────────────────────────────────────────
    GREETING           = "greeting"            # 问候/开场
    FEEDBACK           = "feedback"            # 学习反馈/好评
    COMPLAINT          = "complaint"           # 学习受挫/体验抱怨
    CORRECTION         = "correction"          # 指出上一轮答非所问/答偏，要求纠偏重答
    ESCALATION         = "escalation"          # 要求升级/教务处理
    HUMAN_HANDOFF      = "human_handoff"       # 转人工名师/班主任
    OTHER              = "other"               # 其他/需澄清


class UrgencyLevel(Enum):
    LOW      = 1
    MEDIUM   = 2
    HIGH     = 3
    CRITICAL = 4


@dataclass
class IntentResult:
    intent:        IntentCategory
    confidence:    float
    urgency:       UrgencyLevel
    intent_group:  str
    entities:      Dict[str, List[str]]   # 抽取的教育结构化参数
    reasoning:     str
    latency_ms:    float
    source_scores: Dict[str, float] = field(default_factory=dict)


# ── Few-shot 模板（同时用于 LLM 示例和 Embedding 匹配）────────────────────────
_TEMPLATES: Dict[IntentCategory, List[str]] = {
    IntentCategory.KNOWLEDGE_QA: [
        "什么是导数的几何意义？",
        "TCP三次握手和四次挥手有什么区别？",
        "帮我讲一下操作系统的虚拟内存原理",
    ],
    IntentCategory.CONCEPT_EXPLAIN: [
        "能通俗解释一下什么是动态规划的状态转移方程吗？",
        "牛顿第二定律和惯性参考系怎么理解？",
        "线性代数里特征值和特征向量到底代表什么？",
    ],
    IntentCategory.FORMULA_DERIVATION: [
        "分部积分公式是怎么推导出来的？",
        "贝叶斯公式和条件概率公式有什么区别和联系？",
        "帮我推导一下等比数列求和公式",
    ],
    IntentCategory.HOMEWORK_TUTOR: [
        "这道高数作业题我卡住了，能一步步提示我怎么做吗？",
        "帮我辅导一下这道动态规划编程题的思路",
        "今晚的物理作业电磁感应大题完全没思路",
    ],
    IntentCategory.PROBLEM_SOLVING: [
        "这道求函数极值的题目第一步应该先求导吗？",
        "帮我拆解一下这道二叉树层序遍历的题干思路",
        "已知加速度和时间求位移，这道题该怎么列方程？",
    ],
    IntentCategory.ERROR_DIAGNOSIS: [
        "我这道概率题算出来是1/3但答案是1/2，帮我看看哪一步错了",
        "帮我批改一下这段英文作文的语法错误",
        "这道定积分作业我总是漏掉换元后的上下限，怎么排查错因？",
    ],
    IntentCategory.STUDY_PLAN: [
        "帮我制定一个两周的高数期末复习计划",
        "每天晚上只有2小时，帮我规划一下英语六级学习安排",
        "距离考研还有60天，帮我做个冲刺时间表",
    ],
    IntentCategory.SCHEDULE_PLANNING: [
        "给我安排一份未来30天每天1.5小时的数据结构学习日程",
        "高二下学期数学和物理怎么分配每周学习时间？",
        "寒假4周想系统学完Python基础，帮我排一下周计划",
    ],
    IntentCategory.WEAKNESS_REVIEW: [
        "我导数和立体几何老是错，怎么安排错题复盘和薄弱点巩固？",
        "按艾宾浩斯记忆曲线帮我安排英语单词和错题复习节奏",
        "上次模拟考计算机网络丢分很多，怎么针对性补弱？",
    ],
    IntentCategory.EXAM_CONSULT: [
        "考研408计算机学科专业基础考哪些科目？",
        "英语六级CET-6阅读和听力各占多少分？",
        "高考数学新课标卷题型结构和时间分配是怎样的？",
    ],
    IntentCategory.EXAM_SYLLABUS: [
        "考研数学二大纲里线性代数和高等数学分值占比是多少？",
        "软考软件设计师上午题和下午题的高频考点有哪些？",
        "计算机408考纲中操作系统和数据结构的重点章节是什么？",
    ],
    IntentCategory.EXAM_STRATEGY: [
        "距离六级考试只剩一个月，冲刺阶段怎么提分最有效？",
        "考研二轮强化期应该先刷真题还是继续看网课？",
        "考场上数学压轴题时间不够用，有什么答题策略？",
    ],
    IntentCategory.COURSE_RECOMMEND: [
        "我是零基础大一新生，推荐一门数据结构与算法入门课",
        "想冲刺考研408，有什么适合的体系化课程推荐吗？",
        "高二物理电磁学很差，推荐哪个专题提分课程？",
    ],
    IntentCategory.COURSE_MATCHING: [
        "帮我对比并匹配一门适合基础薄弱同学的高等数学网课",
        "我每天只能学1小时，有没有轻量级的英语六级听力刷题课？",
        "有没有适合准备蓝桥杯和算法面试的Python实战课？",
    ],
    IntentCategory.LEARNING_PATH: [
        "从零开始学AI和Python后端开发，推荐一条完整课程进阶路线",
        "考研数学从基础到强化再到冲刺应该按什么顺序选课？",
        "想把计算机四大件系统学一遍，课程先后学习路径怎么安排？",
    ],
    IntentCategory.GREETING: [
        "你好，老师在吗？",
        "嗨，我想开始今天的学习",
        "早上好",
    ],
    IntentCategory.FEEDBACK: [
        "讲得非常清楚，终于听懂了，谢谢老师！",
        "这个学习计划很实用，好评",
        "步骤提示很有启发，我自己做出来了",
    ],
    IntentCategory.COMPLAINT: [
        "讲得太快了我根本听不懂，体验不好",
        "这套题怎么这么难，学不下去了",
        "之前给的推荐不适合我的基础",
    ],
    IntentCategory.CORRECTION: [
        "你刚刚答非所问了，没有答到点子上",
        "我不是问这个，你理解错我意思了，换种讲法吧",
        "刚才回答跑题了，能不能更通俗地重新解释一下",
    ],
    IntentCategory.ESCALATION: [
        "我需要教务老师介入处理课程退换和分班问题",
        "这个问题太复杂了，帮我升级给教研专家",
        "我要向班主任反馈学习情况",
    ],
    IntentCategory.HUMAN_HANDOFF: [
        "请帮我转人工老师一对一辅导",
        "我要找班主任或者真人助教",
        "转人工教研",
    ],
}

_SPECIFIC_INTENTS = {
    IntentCategory.CONCEPT_EXPLAIN,
    IntentCategory.FORMULA_DERIVATION,
    IntentCategory.PROBLEM_SOLVING,
    IntentCategory.ERROR_DIAGNOSIS,
    IntentCategory.SCHEDULE_PLANNING,
    IntentCategory.WEAKNESS_REVIEW,
    IntentCategory.EXAM_SYLLABUS,
    IntentCategory.EXAM_STRATEGY,
    IntentCategory.COURSE_MATCHING,
    IntentCategory.LEARNING_PATH,
    IntentCategory.CORRECTION,
    IntentCategory.HUMAN_HANDOFF,
}

_GENERIC_INTENTS = {
    IntentCategory.KNOWLEDGE_QA,
    IntentCategory.HOMEWORK_TUTOR,
    IntentCategory.STUDY_PLAN,
    IntentCategory.EXAM_CONSULT,
    IntentCategory.COURSE_RECOMMEND,
    IntentCategory.ESCALATION,
}

_INTENT_GROUPS: Dict[IntentCategory, IntentCategory] = {
    IntentCategory.CONCEPT_EXPLAIN:    IntentCategory.KNOWLEDGE_QA,
    IntentCategory.FORMULA_DERIVATION: IntentCategory.KNOWLEDGE_QA,
    IntentCategory.PROBLEM_SOLVING:    IntentCategory.HOMEWORK_TUTOR,
    IntentCategory.ERROR_DIAGNOSIS:    IntentCategory.HOMEWORK_TUTOR,
    IntentCategory.SCHEDULE_PLANNING:  IntentCategory.STUDY_PLAN,
    IntentCategory.WEAKNESS_REVIEW:    IntentCategory.STUDY_PLAN,
    IntentCategory.EXAM_SYLLABUS:      IntentCategory.EXAM_CONSULT,
    IntentCategory.EXAM_STRATEGY:      IntentCategory.EXAM_CONSULT,
    IntentCategory.COURSE_MATCHING:    IntentCategory.COURSE_RECOMMEND,
    IntentCategory.LEARNING_PATH:      IntentCategory.COURSE_RECOMMEND,
    IntentCategory.HUMAN_HANDOFF:      IntentCategory.ESCALATION,
}

# 紧急关键词（考前紧急/作业截止/情绪危机）
_URGENCY_KEYWORDS = {
    UrgencyLevel.CRITICAL: ["紧急", "马上考试", "明天考试", "崩溃", "受不了", "urgent", "emergency", "立刻转人工"],
    UrgencyLevel.HIGH:     ["今晚交", "今天截止", "马上", "尽快", "考前", "deadline", "hurry"],
    UrgencyLevel.MEDIUM:   ["这周", "下周考试", "最近", "soon", "期末"],
}

# 教育领域实体词典（规则引擎参数提取）
_SUBJECT_KEYWORDS = [
    "高等数学", "高数", "线性代数", "线代", "概率论", "数理统计", "离散数学", "数学",
    "数据结构与算法", "数据结构", "算法", "操作系统", "计算机网络", "计网", "计算机组成原理", "计组",
    "Python", "Java", "C++", "计算机", "物理", "化学", "生物", "英语", "语文", "政治", "历史", "地理",
]

_GRADE_KEYWORDS = [
    "初一", "初二", "初三", "初中", "高一", "高二", "高三", "高中",
    "大一", "大二", "大三", "大四", "本科", "研究生", "大学", "零基础", "在职",
]

_EXAM_KEYWORDS = [
    "考研408", "408", "考研数学一", "考研数学二", "考研数学三", "考研英语", "考研",
    "高考", "中考", "CET-6", "CET-4", "六级", "四级", "雅思", "托福", "软考", "蓝桥杯", "期末考试", "期末考", "期中考试",
]

_TOPIC_KEYWORDS = [
    "导数", "微积分", "定积分", "不定积分", "分部积分", "极限", "泰勒公式", "级数",
    "矩阵", "特征值", "特征向量", "行列式", "贝叶斯", "正态分布", "随机变量",
    "动态规划", "二叉树", "红黑树", "图论", "最短路径", "回溯", "链表", "排序",
    "TCP三次握手", "三次握手", "四次挥手", "HTTP", "HTTPS", "拥塞控制", "子网划分",
    "虚拟内存", "进程调度", "死锁", "页表", "缓存", "流水线", "中断",
    "牛顿第二定律", "电磁感应", "动量守恒", "能量守恒", "电路", "立体几何", "圆锥曲线", "函数",
    "长难句", "阅读理解", "完形填空", "作文", "听力", "虚拟语气", "定语从句",
]

_DIFFICULTY_KEYWORDS = [
    "零基础", "入门", "基础薄弱", "基础", "中等", "强化", "进阶", "拔高", "冲刺", "压轴题", "困难",
]


def _cosine(a: List[float], b: List[float]) -> float:
    """纯 Python 余弦相似度，不依赖 numpy。"""
    dot = sum(x * y for x, y in zip(a, b))
    na  = sum(x * x for x in a) ** 0.5
    nb  = sum(x * x for x in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


class IntentRecognizer:
    """
    知路教育场景端到端意图识别器。

    三路并行/融合（LLM Few-shot + Embedding + 规则模式匹配），
    同时结合规则引擎提取学科/学段/考试/周期/知识点/难度等结构化参数。
    """

    def __init__(
        self,
        api_key: str,
        base_url: Optional[str] = None,
        model: str = "claude-3-5-sonnet-20241022",
        confidence_threshold: float = 0.5,
        embedding_service: Optional[EmbeddingService] = None,
    ):
        kwargs: Dict[str, Any] = {"api_key": api_key, "timeout": 12.0}
        if base_url:
            kwargs["base_url"] = base_url
        self.client    = AsyncAnthropic(**kwargs)
        self.model     = model
        self.threshold = confidence_threshold
        self._embedding_service = embedding_service or EmbeddingService()
        self._embedding_enabled = True

        # 每实例深拷贝模板，避免多实例与测试间互相污染，并加锁防异步切片错位
        self._templates: Dict[IntentCategory, List[str]] = {
            cat: list(tpls) for cat, tpls in _TEMPLATES.items()
        }
        self._max_templates_per_cat = 50
        self._tpl_lock = asyncio.Lock()
        self._tpl_embeddings: Dict[IntentCategory, List[List[float]]] = {}
        self._cache: Dict[str, IntentResult] = {}
        self.cache_hits   = 0
        self.cache_misses = 0

    async def aclose(self) -> None:
        close_fn = getattr(self.client, "close", None)
        if callable(close_fn):
            res = close_fn()
            if asyncio.iscoroutine(res):
                await res

    # ── 公开接口 ──────────────────────────────────────────────────────────────

    async def recognize(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> IntentResult:
        """
        识别学生意图并提取教育结构化实体。

        history 格式：[{"role": "user"/"assistant", "content": "..."}]
        """
        key = self._cache_key(message, history)
        if key in self._cache:
            self.cache_hits += 1
            cached = self._cache[key]
            return IntentResult(
                intent=cached.intent,
                confidence=cached.confidence,
                urgency=cached.urgency,
                intent_group=cached.intent_group,
                entities={k: list(v) for k, v in cached.entities.items()},
                reasoning=cached.reasoning,
                latency_ms=cached.latency_ms,
                source_scores=dict(cached.source_scores),
            )
        self.cache_misses += 1

        t0 = time.monotonic()

        llm_task = asyncio.create_task(self._llm_recognize(message, history))
        emb_task = asyncio.create_task(self._embedding_recognize(message)) if self._embedding_enabled else None
        pat      = self._pattern_recognize(message)

        if emb_task:
            llm, emb = await asyncio.gather(llm_task, emb_task)
        else:
            llm = await llm_task
            emb = {"intent": IntentCategory.OTHER, "confidence": 0.0}

        intent, confidence, source_scores = self._vote(llm, emb, pat)
        entities = self._extract_entities(message)
        urgency  = self._urgency(message, intent)

        result = IntentResult(
            intent=intent,
            confidence=confidence,
            urgency=urgency,
            intent_group=self._intent_group(intent),
            entities=entities,
            reasoning=llm.get("reasoning", ""),
            latency_ms=(time.monotonic() - t0) * 1000,
            source_scores=source_scores,
        )

        if len(self._cache) >= 1000:
            for k in list(self._cache)[:500]:
                del self._cache[k]
        self._cache[key] = result
        return result

    def learn(self, message: str, correct: IntentCategory) -> None:
        """在线学习：将纠正样本加入实例模板（带上限控制），清除对应 Embedding 缓存。"""
        clean_msg = self._clean_text(message).strip()
        if not clean_msg:
            return
        tpls = self._templates.setdefault(correct, [])
        if clean_msg not in tpls:
            if len(tpls) >= self._max_templates_per_cat:
                tpls.pop(1 if len(tpls) > 1 else 0)
            tpls.append(clean_msg)
            self._tpl_embeddings.pop(correct, None)
            self._cache.clear()
            logger.info(f"学习新样本 → {correct.value}: {clean_msg[:40]}")

    # ── 三路识别策略 ──────────────────────────────────────────────────────────

    async def _llm_recognize(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]],
    ) -> Dict[str, Any]:
        """策略 1：LLM Few-shot 语义理解。"""
        message = self._clean_text(message)
        examples = "\n".join(
            f'  学生消息: "{t}" → 意图: {cat.value}'
            for cat, tpls in self._templates.items()
            for t in tpls[:1]
        )
        ctx = ""
        if history:
            ctx = "\n最近对话:\n" + "\n".join(
                f"  {self._clean_text(m.get('role', 'user'))}: {self._clean_text(m.get('content', ''))}"
                for m in history[-3:]
            )

        prompt = f"""你是「知路教育辅导平台」的意图分析专家。根据示例判断学生消息的核心意图，返回 JSON。
如果消息能够匹配细粒度教育意图，请优先返回细粒度意图，而不是宽泛大类：
- 概念/原理解析优先返回 concept_explain，公式推导辨析优先返回 formula_derivation
- 具体做题引导优先返回 problem_solving，错题诊断批改优先返回 error_diagnosis
- 日程/周计划规划优先返回 schedule_planning，薄弱点/错题复盘计划优先返回 weakness_review
- 考纲/题型/分值咨询优先返回 exam_syllabus，备考冲刺策略优先返回 exam_strategy
- 选课对比匹配优先返回 course_matching，体系化进阶路线优先返回 learning_path
- 指出上一轮AI回答跑题、答非所问或要求换种讲法优先返回 correction
- 明确要求真人老师/班主任优先返回 human_handoff

示例:
{examples}
{ctx}
学生消息: "{message}"

返回格式（仅 JSON，不要其他文字）:
{{"intent": "<意图值>", "confidence": <0-1>, "reasoning": "<一句话说明>"}}

可选意图: {", ".join(c.value for c in IntentCategory)}"""
        prompt = self._clean_text(prompt)

        try:
            resp = await asyncio.wait_for(
                self.client.messages.create(
                    model=self.model,
                    max_tokens=256,
                    temperature=0.1,
                    messages=[{"role": "user", "content": prompt}],
                ),
                timeout=10.0,
            )
            raw = extract_text_content(resp.content)
            s, e = raw.find("{"), raw.rfind("}") + 1
            data = json.loads(raw[s:e])
            try:
                data["intent"] = IntentCategory(data["intent"])
            except (ValueError, KeyError):
                data["intent"] = IntentCategory.OTHER
            try:
                conf = float(data.get("confidence", 0.0) or 0.0)
            except (TypeError, ValueError):
                conf = 0.0
            data["confidence"] = max(0.0, min(1.0, conf))
            return data
        except Exception as ex:
            logger.warning(f"LLM 意图识别失败: {ex}")
            return {"intent": IntentCategory.OTHER, "confidence": 0.0, "reasoning": "LLM 失败", "failed": True}

    async def _embedding_recognize(self, message: str) -> Dict[str, Any]:
        """策略 2：Embedding 向量相似度匹配。"""
        try:
            await self._load_template_embeddings()
            msg_vec = await self._embed_text(message)

            best_cat, best_score = IntentCategory.OTHER, 0.0
            for cat, vecs in self._tpl_embeddings.items():
                score = max(_cosine(msg_vec, v) for v in vecs)
                if score > best_score:
                    best_score, best_cat = score, cat

            return {"intent": best_cat, "confidence": best_score}
        except Exception as ex:
            logger.warning(f"Embedding 识别失败: {ex}")
            return {"intent": IntentCategory.OTHER, "confidence": 0.0}

    def _pattern_recognize(self, message: str) -> Dict[str, Any]:
        """策略 3：教育规则关键词模式匹配（同步，零延迟兜底）。"""
        msg = message.lower()
        specific_patterns = {
            IntentCategory.HUMAN_HANDOFF:      ["转人工", "真人老师", "找班主任", "人工助教", "一对一人工", "人工客服"],
            IntentCategory.CORRECTION:         ["答非所问", "没答到点上", "没有答到点", "回答跑题", "答偏了", "我不是问这个", "你理解错了", "你没听懂", "换种讲法", "换个讲法", "讲得太抽象", "再通俗点"],
            IntentCategory.FORMULA_DERIVATION: ["推导", "证明公式", "公式怎么来", "公式区别", "推导过程"],
            IntentCategory.CONCEPT_EXPLAIN:    ["什么是", "怎么理解", "几何意义", "物理意义", "原理是什么", "通俗解释", "区别是什么", "含义"],
            IntentCategory.ERROR_DIAGNOSIS:    ["哪一步错", "哪里错了", "错因", "批改", "改错", "为什么算错", "错题分析", "答案不对"],
            IntentCategory.PROBLEM_SOLVING:    ["这道题", "怎么做", "没思路", "解题思路", "提示一下", "一步步", "列方程", "求极值", "作业题"],
            IntentCategory.WEAKNESS_REVIEW:    ["薄弱点", "错题复盘", "补弱", "艾宾浩斯", "总是错", "老是错", "巩固计划"],
            IntentCategory.SCHEDULE_PLANNING:  ["学习计划", "复习计划", "时间表", "日程", "周计划", "学习安排", "规划一下", "每天学"],
            IntentCategory.EXAM_SYLLABUS:      ["考纲", "考试大纲", "分值", "题型", "高频考点", "考哪些科目", "重点章节"],
            IntentCategory.EXAM_STRATEGY:      ["备考策略", "冲刺阶段", "答题策略", "怎么提分", "刷真题", "时间分配", "备考节奏"],
            IntentCategory.LEARNING_PATH:      ["学习路线", "进阶路线", "学习路径", "先学什么", "选课顺序", "路线图"],
            IntentCategory.COURSE_MATCHING:    ["推荐课程", "推荐一门", "推荐个课", "选课", "网课", "刷题课", "提分课", "课程推荐"],
        }
        generic_patterns = {
            IntentCategory.ESCALATION:       ["教务", "班主任", "投诉", "退课", "换班", "升级处理"],
            IntentCategory.COMPLAINT:        ["听不懂", "讲太快", "学不下去", "太难了", "体验差", "不适合"],
            IntentCategory.FEEDBACK:         ["听懂了", "非常清楚", "很有帮助", "谢谢老师", "好评", "做出来了"],
            IntentCategory.GREETING:         ["你好", "您好", "嗨", "hello", "hi", "早上好", "老师好"],
            IntentCategory.KNOWLEDGE_QA:     ["知识点", "概念", "公式", "原理", "讲解", "答疑"],
            IntentCategory.HOMEWORK_TUTOR:   ["作业", "题目", "辅导", "练习题", "编程题"],
            IntentCategory.STUDY_PLAN:       ["计划", "规划", "安排", "复盘", "打卡"],
            IntentCategory.EXAM_CONSULT:     ["考试", "考研", "高考", "六级", "四级", "408", "考点"],
            IntentCategory.COURSE_RECOMMEND: ["课程", "网课", "教程", "试听", "报班"],
        }

        best_cat, best_score = self._best_pattern_match(msg, specific_patterns)
        if best_cat != IntentCategory.OTHER:
            return {"intent": best_cat, "confidence": best_score}

        best_cat, best_score = self._best_pattern_match(msg, generic_patterns)
        return {"intent": best_cat, "confidence": best_score}

    # ── 投票合并 ──────────────────────────────────────────────────────────────

    def _vote(self, llm: Dict, emb: Dict, pat: Dict) -> tuple[IntentCategory, float, Dict[str, float]]:
        """三路加权投票，支持规则对宽泛大类的细粒度修正。"""
        source_scores = {
            "llm": float(llm.get("confidence", 0.0) or 0.0),
            "embedding": float(emb.get("confidence", 0.0) or 0.0),
            "pattern": float(pat.get("confidence", 0.0) or 0.0),
        }
        if llm.get("failed"):
            pat_intent = pat.get("intent", IntentCategory.OTHER)
            pat_conf = source_scores["pattern"]
            emb_intent = emb.get("intent", IntentCategory.OTHER)
            emb_conf = source_scores["embedding"]
            # LLM 不可用时，优先采用明确命中的规则细粒度意图，其次回退 Embedding
            if pat_intent != IntentCategory.OTHER and pat_conf >= 0.5:
                return pat_intent, pat_conf, source_scores
            if emb_intent != IntentCategory.OTHER and emb_conf > 0:
                return emb_intent, emb_conf, source_scores
            return IntentCategory.OTHER, 0.0, source_scores

        if self._embedding_enabled:
            weights = [(llm, 0.7), (emb, 0.2), (pat, 0.1)]
        else:
            weights = [(llm, 0.85), (pat, 0.15)]
        scores: Dict[IntentCategory, float] = {}
        for result, w in weights:
            cat  = result.get("intent", IntentCategory.OTHER)
            try:
                conf = max(0.0, min(1.0, float(result.get("confidence", 0.0) or 0.0)))
            except (TypeError, ValueError):
                conf = 0.0
            scores[cat] = scores.get(cat, 0.0) + w * conf

        best = max(scores, key=scores.get)  # type: ignore
        best_score = scores[best]
        pat_intent = pat.get("intent", IntentCategory.OTHER)
        pat_conf = float(pat.get("confidence", 0.0) or 0.0)
        if best in _GENERIC_INTENTS and pat_intent in _SPECIFIC_INTENTS and pat_conf >= 0.5 and best_score < 0.8:
            source_scores["refined_by_pattern"] = pat_conf
            return pat_intent, max(best_score, pat_conf), source_scores
        if best_score < self.threshold:
            return IntentCategory.OTHER, best_score, source_scores
        return best, best_score, source_scores

    # ── 教育结构化参数提取（规则引擎）────────────────────────────────────────

    def _extract_entities(self, message: str) -> Dict[str, List[str]]:
        """用规则引擎零延迟提取教育领域结构化参数。"""
        text = self._clean_text(message)
        lowered = text.lower()

        subjects = [kw for kw in _SUBJECT_KEYWORDS if kw.lower() in lowered]
        grades = [kw for kw in _GRADE_KEYWORDS if kw.lower() in lowered]
        exams = [kw for kw in _EXAM_KEYWORDS if kw.lower() in lowered]
        topics = [kw for kw in _TOPIC_KEYWORDS if kw.lower() in lowered]
        difficulties = [kw for kw in _DIFFICULTY_KEYWORDS if kw.lower() in lowered]
        timeframes = re.findall(
            r"(\d+\s*(?:天|周|个月|月|小时|分钟)|(?:一|两|二|三|四|六|半)(?:天|周|个月|学期|小时)|每天\s*\d+(?:\.\d+)?\s*(?:小时|h)|寒假|暑假|考前|期末|本学期|这周|下周)",
            text,
            re.I,
        )

        return {
            "subject": self._unique(subjects),
            "grade_level": self._unique(grades),
            "exam_type": self._unique(exams),
            "topic": self._unique(topics),
            "timeframe": self._unique(timeframes),
            "difficulty": self._unique(difficulties),
        }

    # ── 辅助方法 ──────────────────────────────────────────────────────────────

    async def _load_template_embeddings(self) -> None:
        async with self._tpl_lock:
            missing = [cat for cat in self._templates if cat not in self._tpl_embeddings]
            if not missing:
                return

            # 在 await 前快照每个类别的模板与长度，防止并发 learn() 导致向量切片错位
            snapshot = [(cat, list(self._templates[cat])) for cat in missing]
            all_texts = [t for _, tpls in snapshot for t in tpls]
            if not all_texts:
                return
            if self._embedding_service is not None:
                vecs = await self._embedding_service.aembed_texts(all_texts)
            else:
                vecs = [await self._embed_text(text) for text in all_texts]
            idx = 0
            for cat, tpls in snapshot:
                n = len(tpls)
                self._tpl_embeddings[cat] = vecs[idx: idx + n]
                idx += n

    async def _embed_text(self, text: str) -> List[float]:
        if self._embedding_service is not None:
            return await self._embedding_service.aembed_text(text)
        return self._local_embedding(text)

    @staticmethod
    def _local_embedding(text: str, dims: int = 256) -> List[float]:
        normalized = text.lower().strip()
        vec = [0.0] * dims
        tokens = set()
        for n in (1, 2, 3):
            if len(normalized) >= n:
                tokens.update(normalized[i:i + n] for i in range(len(normalized) - n + 1))
        if not tokens:
            tokens.add(normalized)

        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % dims
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        return vec

    def _urgency(self, message: str, intent: IntentCategory) -> UrgencyLevel:
        msg = message.lower()
        for level, kws in _URGENCY_KEYWORDS.items():
            if any(kw in msg for kw in kws):
                return level
        if intent in (IntentCategory.ESCALATION, IntentCategory.HUMAN_HANDOFF):
            return UrgencyLevel.HIGH
        if intent == IntentCategory.COMPLAINT:
            return UrgencyLevel.MEDIUM
        return UrgencyLevel.LOW

    def _cache_key(self, message: str, history: Optional[List[Dict[str, str]]] = None) -> str:
        clean_msg = self._clean_text(message).strip()
        payload: Dict[str, Any] = {"message_sha256": hashlib.sha256(clean_msg.encode("utf-8")).hexdigest()}
        if history:
            payload["history"] = [
                {
                    "role": self._clean_text(item.get("role", ""))[:20],
                    "content": self._clean_text(item.get("content", ""))[:160],
                }
                for item in history[-3:]
            ]
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.md5(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def _unique(values: List[str]) -> List[str]:
        return list(dict.fromkeys(value.strip() for value in values if value and value.strip()))

    @staticmethod
    def _best_pattern_match(
        message: str,
        patterns: Dict[IntentCategory, List[str]],
    ) -> tuple[IntentCategory, float]:
        best_cat, best_score = IntentCategory.OTHER, 0.0
        for cat, kws in patterns.items():
            hits = sum(1 for kw in kws if kw in message)
            if not hits:
                continue
            score = min(1.0, 0.55 + 0.2 * (hits - 1))
            if score > best_score:
                best_score, best_cat = score, cat
        return best_cat, best_score

    @staticmethod
    def _intent_group(intent: IntentCategory) -> str:
        return _INTENT_GROUPS.get(intent, intent).value

    @staticmethod
    def _clean_text(value: Any) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            value = str(value)
        return value.encode("utf-8", errors="ignore").decode("utf-8")

    @property
    def cache_stats(self) -> Dict[str, Any]:
        total = self.cache_hits + self.cache_misses
        return {
            "size": len(self._cache),
            "hits": self.cache_hits,
            "misses": self.cache_misses,
            "hit_rate": self.cache_hits / total if total else 0.0,
        }
