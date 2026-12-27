"""
知路教育辅导平台 —— 多 Agent 专属工具定义与实现

所有 Agent 工具集中在此，编排器按角色白名单暴露并做 JSON Schema 严格校验：
  - 共享 RAG 工具：search_knowledge_base（支持分层 knowledge layer 与学科过滤）
  - GeneralAgent：inspect_request_context、suggest_learning_fields
  - KnowledgeQAAgent：lookup_concept_card、build_concept_comparison
  - HomeworkTutorAgent：decompose_homework_problem、diagnose_student_mistake
  - StudyPlanAgent：generate_study_schedule、calculate_review_intervals
  - ExamConsultAgent：query_exam_blueprint、estimate_prep_roadmap
  - CourseRecommendAgent：match_courses、build_learning_path
  - EscalationAgent：create_handoff_summary
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional, TYPE_CHECKING, Union

if TYPE_CHECKING:
    from agents.agent_orchestrator import Request


AgentToolHandler = Callable[["Request", Dict[str, Any]], Union[Any, Awaitable[Any]]]


@dataclass(frozen=True)
class AgentToolSpec:
    """Agent 可见工具的定义和执行函数。"""

    name: str
    description: str
    input_schema: Dict[str, Any]
    handler: AgentToolHandler


def make_tool(
    name: str,
    description: str,
    properties: Dict[str, Any],
    handler: AgentToolHandler,
    required: Optional[List[str]] = None,
) -> AgentToolSpec:
    """创建带严格 JSON Schema 的 Agent 工具。"""
    return AgentToolSpec(
        name=name,
        description=description,
        input_schema={
            "type": "object",
            "properties": properties,
            "required": required or [],
            "additionalProperties": False,
        },
        handler=handler,
    )


# ── 1. GeneralAgent 工具（通用学习导诊）───────────────────────────────────────

def inspect_request_context(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """返回当前学习请求的意图、紧急度、教育实体和上下文状态快照。"""
    return {
        "intent": req.intent.value if req.intent else None,
        "intent_group": req.intent_group,
        "urgency": req.urgency.name if req.urgency else None,
        "intent_confidence": round(req.intent_confidence, 4),
        "entities": req.entities or {},
        "context_available": bool(req.context),
        "requested_focus": str(args.get("focus", "general"))[:40],
    }


def suggest_learning_fields(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """根据当前教育意图，建议下一轮只需向学生补充的关键学情字段。"""
    intent = req.intent.value if req.intent else "other"
    entities = req.entities or {}
    fields: List[str] = []

    if intent in {"knowledge_qa", "concept_explain", "formula_derivation"}:
        if not entities.get("subject"):
            fields.append("具体学科（如高数/数据结构/物理/英语）")
        if not entities.get("grade_level"):
            fields.append("当前学段或基础水平（零基础/高中/大学）")
    elif intent in {"homework_tutor", "problem_solving", "error_diagnosis"}:
        fields.extend(["完整题干与已知条件", "你目前的解题思路或卡住的步骤"])
    elif intent in {"study_plan", "schedule_planning", "weakness_review"}:
        if not entities.get("timeframe"):
            fields.append("目标周期与每日可投入学习时长")
        if not entities.get("exam_type") and not entities.get("subject"):
            fields.append("目标考试或重点学科")
        fields.append("当前最薄弱的 1-2 个章节")
    elif intent in {"exam_consult", "exam_syllabus", "exam_strategy"}:
        if not entities.get("exam_type"):
            fields.append("具体考试类型（如考研408/考研数学二/高考/CET-6）")
        fields.append("当前复习阶段与目标分数")
    elif intent in {"course_recommend", "course_matching", "learning_path"}:
        if not entities.get("difficulty") and not entities.get("grade_level"):
            fields.append("当前基础水平（零基础/有基础/冲刺）")
        if not entities.get("subject") and not entities.get("exam_type"):
            fields.append("目标学科或考试方向")
    else:
        fields.append("想解决的具体学习场景（知识点答疑/作业辅导/学习计划/考试咨询/课程推荐）")

    return {
        "intent": intent,
        "required_fields": fields,
        "known_entities": entities,
    }


# ── 2. KnowledgeQAAgent 工具（知识点答疑）────────────────────────────────────

_CONCEPT_CARDS: Dict[str, Dict[str, Any]] = {
    "导数": {
        "subject": "高等数学",
        "definition": "函数 y=f(x) 在点 x0 处的瞬时变化率，定义为极限 lim(Δx→0) [f(x0+Δx)-f(x0)]/Δx。",
        "geometry": "曲线在点 (x0, f(x0)) 处切线的斜率。",
        "prerequisites": ["函数极限", "函数连续性"],
        "key_formulas": ["(x^n)' = n·x^(n-1)", "(e^x)' = e^x", "(ln x)' = 1/x", "(uv)' = u'v + uv'"],
        "common_pitfalls": ["可导必连续，但连续不一定可导（如 |x| 在 0 点）", "驻点 f'(x)=0 不一定是极值点（如 x^3）"],
    },
    "分部积分": {
        "subject": "高等数学",
        "definition": "由乘积求导法则逆推得到的积分方法，将难积分项转化为易积分项。",
        "geometry": "把乘积微分的面积差转化为更易求解的积分形式。",
        "prerequisites": ["导数乘积法则", "基本不定积分表"],
        "key_formulas": ["∫u dv = uv - ∫v du", "选取 u 优先级口诀：反、对、幂、指、三"],
        "common_pitfalls": ["u 和 dv 选反导致越积越复杂", "定积分分部时忘记对 uv 代入上下限"],
    },
    "动态规划": {
        "subject": "数据结构与算法",
        "definition": "将复杂问题拆解为重叠子问题，利用最优子结构通过状态转移表自底向上求解。",
        "geometry": "在状态转移 DAG（有向无环图）上按拓扑序求最优路径。",
        "prerequisites": ["递归与记忆化搜索", "数组与复杂度分析"],
        "key_formulas": ["0-1 背包：dp[j] = max(dp[j], dp[j-w[i]] + v[i])（容量逆序）"],
        "common_pitfalls": ["0-1 背包与完全背包遍历顺序混淆", "初始化边界（0 还是 -∞）设置错误"],
    },
    "tcp三次握手": {
        "subject": "计算机网络",
        "definition": "TCP 面向连接传输建立前，客户端与服务端通过 SYN / SYN-ACK / ACK 三次报文交互同步序列号并确认双工能力。",
        "geometry": "C --SYN--> S, S --SYN+ACK--> C, C --ACK--> S",
        "prerequisites": ["TCP 报文首部标志位", "序列号与确认号机制"],
        "key_formulas": ["第二次握手 ack = x + 1", "第三次握手 ack = y + 1"],
        "common_pitfalls": ["误以为第三次握手不能携带应用层数据（实际可以）", "混淆三次握手与四次挥手 TIME-WAIT 2MSL 原因"],
    },
    "虚拟内存": {
        "subject": "操作系统",
        "definition": "基于程序局部性原理，通过请求分页与外存置换为进程提供大于物理内存的逻辑地址空间。",
        "geometry": "逻辑地址 → 快表 TLB / 页表 → 物理页框（缺页则触发缺页中断）",
        "prerequisites": ["分页存储管理", "中断处理机制"],
        "key_formulas": ["有效访问时间 EAT = (1-p)·ma + p·缺页处理时间"],
        "common_pitfalls": ["FIFO 页面置换可能出现 Belady 异常", "工作集大于物理块数会引发系统抖动"],
    },
    "特征值": {
        "subject": "线性代数",
        "definition": "满足 Aα = λα（α≠0）的数 λ 称为矩阵 A 的特征值，α 为对应特征向量。",
        "geometry": "线性变换 A 在特征向量方向上只进行 λ 倍伸缩而不改变方向。",
        "prerequisites": ["矩阵乘法", "行列式与齐次线性方程组"],
        "key_formulas": ["|λE - A| = 0", "∑λ_i = tr(A)", "∏λ_i = |A|"],
        "common_pitfalls": ["忘记特征向量必须是非零向量", "重根特征值未验证线性无关特征向量个数是否等于重数"],
    },
    "牛顿第二定律": {
        "subject": "物理",
        "definition": "物体加速度的大小与所受合外力成正比、与质量成反比，方向与合外力方向相同。",
        "geometry": "正交分解后在 x、y 轴上独立列式：ΣFx = m·ax，ΣFy = m·ay。",
        "prerequisites": ["受力分析", "矢量合成与正交分解"],
        "key_formulas": ["F_合 = m·a"],
        "common_pitfalls": ["漏画摩擦力或支持力", "非惯性参考系中未引入惯性力直接套用"],
    },
}


def lookup_concept_card(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """查询结构化核心知识点卡片（定义、公式、前置知识、易错点）。"""
    concept = str(args.get("concept", "")).strip()
    subject = str(args.get("subject", "")).strip()
    lowered = concept.lower()

    if lowered:
        for key, card in _CONCEPT_CARDS.items():
            if key in lowered or lowered in key:
                return {
                    "found": True,
                    "concept": key,
                    **card,
                }

    return {
        "found": False,
        "concept": concept,
        "subject": subject or (req.entities.get("subject", ["通用"])[0] if req.entities else "通用"),
        "note": "未命中本地概念速查卡，请结合 search_knowledge_base 检索教材分层知识库并按标准教学结构讲解。",
    }


def build_concept_comparison(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """构建两个易混淆知识点的结构化对比维度，辅助辨析讲解。"""
    concept_a = str(args.get("concept_a", "")).strip()
    concept_b = str(args.get("concept_b", "")).strip()
    if not concept_a or not concept_b:
        return {"success": False, "error": "concept_a 和 concept_b 均不能为空"}

    return {
        "success": True,
        "pair": [concept_a, concept_b],
        "comparison_dimensions": [
            "核心定义与本质目标",
            "适用前提与边界条件",
            "关键公式 / 执行流程差异",
            "典型应用场景对比",
            "考试高频混淆点与区分口诀",
        ],
        "teaching_tip": f"先用一句话区分「{concept_a}」和「{concept_b}」的核心差异，再给出 1 个对比案例和 1 道辨析小测。",
    }


# ── 3. HomeworkTutorAgent 工具（作业辅导）────────────────────────────────────

def decompose_homework_problem(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """将作业题拆解为阶梯式苏格拉底引导框架，避免直接泄露完整答案。"""
    subject = str(args.get("subject", "")).strip() or (
        req.entities.get("subject", ["通用学科"])[0] if req.entities else "通用学科"
    )
    problem_summary = str(args.get("problem_summary", req.message))[:180]
    hint_level = int(args.get("hint_level", 1) or 1)
    hint_level = max(1, min(3, hint_level))

    level_guidance = {
        1: "Level 1（方向启发）：仅帮学生提炼已知条件、求解目标和需要联想的定理/公式，不写出中间运算。",
        2: "Level 2（步骤拆解）：给出分步框架和第一步关键变换示例，留出核心计算与推理让学生接力完成。",
        3: "Level 3（全流程核对）：学生已尝试作答后，逐步核对关键推导步骤、解释转折原因并出一道变式巩固题。",
    }

    return {
        "subject": subject,
        "problem_summary": problem_summary,
        "hint_level": hint_level,
        "pedagogy_rule": level_guidance[hint_level],
        "decomposition_steps": [
            "1. 提取已知条件、隐藏约束与定义域",
            "2. 明确最终求解目标与输出形式",
            "3. 匹配 1-2 个关联知识点/公式",
            "4. 给出当前层级启发提示，并向学生抛出一个检查性引导问题",
        ],
        "direct_answer_allowed": False,
    }


def diagnose_student_mistake(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """对学生的作业错解进行错因分类与针对性纠正建议。"""
    mistake_type = str(args.get("mistake_type", "unknown")).strip().lower()
    student_step = str(args.get("student_step", ""))[:160]

    taxonomy = {
        "concept": ("概念或定理条件混淆", "回到核心定义检查前提条件（如定义域、可导性、惯性系、最优子结构），先辨析再重算。"),
        "formula": ("公式记忆或套用错误", "核对公式符号、系数与适用范围，例如分部积分 u/dv 选取或换元同步换限。"),
        "calculation": ("代数变形或计算失误", "把复杂步骤拆成两行书写，每步做量纲/特值/正负号校验。"),
        "boundary": ("边界条件或分类讨论遗漏", "列出极端值、零点、数组越界、空输入或特殊情形逐一验证。"),
        "reading": ("审题遗漏关键条件", "圈画题干中的所有限定词（如「非负」「闭区间」「至少」「无向图」）。"),
    }
    label, remediation = taxonomy.get(
        mistake_type,
        ("待细分错因", "请定位第一步出现偏差的算式或逻辑跳跃，再归类为概念/公式/计算/边界/审题五类之一。"),
    )
    return {
        "mistake_type": mistake_type,
        "diagnosis_label": label,
        "student_step_excerpt": student_step,
        "remediation_action": remediation,
        "follow_up": "纠错完成后记录入薄弱知识点画像，并在 1 天、4 天、7 天后安排变式题复盘。",
    }


# ── 4. StudyPlanAgent 工具（学习计划）────────────────────────────────────────

def generate_study_schedule(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """根据周期、每日学时、学科和薄弱点生成分阶段学习计划配比。"""
    days = max(3, min(365, int(args.get("days", 14) or 14)))
    daily_hours = max(0.5, min(12.0, float(args.get("daily_hours", 2.0) or 2.0)))
    subject = str(args.get("subject", "")).strip() or (
        req.entities.get("subject", ["综合学科"])[0] if req.entities else "综合学科"
    )
    weak_topics_raw = str(args.get("weak_topics", "")).strip()
    weak_topics = [t.strip() for t in weak_topics_raw.replace("，", ",").split(",") if t.strip()]

    total_hours = round(days * daily_hours, 1)
    if days <= 14:
        phases = [
            {"phase": "阶段 1：核心概念与薄弱点扫盲", "ratio": 0.4, "days": max(1, round(days * 0.4))},
            {"phase": "阶段 2：专题刷题与错题复盘", "ratio": 0.4, "days": max(1, round(days * 0.4))},
            {"phase": "阶段 3：限时模拟与查漏补缺", "ratio": 0.2, "days": max(1, days - max(1, round(days * 0.4)) * 2)},
        ]
    else:
        p1 = max(2, round(days * 0.45))
        p2 = max(2, round(days * 0.35))
        p3 = max(1, days - p1 - p2)
        phases = [
            {"phase": "一轮基础夯实（教材梳理 + 基础题）", "ratio": 0.45, "days": p1},
            {"phase": "二轮专题强化（薄弱点突破 + 错题归类）", "ratio": 0.35, "days": p2},
            {"phase": "三轮真题冲刺（限时套卷 + 考前复盘）", "ratio": 0.20, "days": p3},
        ]

    for p in phases:
        p["estimated_hours"] = round(p["days"] * daily_hours, 1)

    return {
        "subject": subject,
        "total_days": days,
        "daily_hours": daily_hours,
        "total_hours": total_hours,
        "weak_topics": weak_topics,
        "phases": phases,
        "daily_template": {
            "new_learning_pct": 50,
            "practice_pct": 35,
            "review_pct": 15,
        },
        "feasibility_note": "建议每 6 天留 1 天缓冲与周复盘，避免计划积压。",
    }


def calculate_review_intervals(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """基于艾宾浩斯遗忘曲线生成错题与知识点复盘时间节点。"""
    topic = str(args.get("topic", "核心薄弱知识点")).strip()
    total_days = max(7, min(180, int(args.get("total_days", 30) or 30)))
    base_curve = [1, 2, 4, 7, 15, 30, 60]
    checkpoints = [d for d in base_curve if d <= total_days]
    if not checkpoints:
        checkpoints = [1, 2, 4, 7]

    schedule = [
        {
            "day": d,
            "focus": (
                "重做原错题（遮盖答案）" if d <= 4
                else "做 2 道同类变式题验证迁移" if d <= 15
                else "限时综合套题抽测"
            ),
        }
        for d in checkpoints
    ]
    return {
        "topic": topic,
        "total_days": total_days,
        "ebbinghaus_checkpoints": schedule,
    }


# ── 5. ExamConsultAgent 工具（考试咨询）──────────────────────────────────────

_EXAM_BLUEPRINTS: Dict[str, Dict[str, Any]] = {
    "考研408": {
        "exam_name": "全国硕士研究生招生考试计算机学科专业基础（408）",
        "full_score": 150,
        "duration_min": 180,
        "subjects": {"数据结构": 45, "计算机组成原理": 45, "操作系统": 35, "计算机网络": 25},
        "question_types": ["单项选择题 40 题×2 分 = 80 分", "综合应用题 7 题 = 70 分"],
        "high_freq_topics": ["树与图算法设计", "Cache/流水线/指令系统", "进程同步互斥与虚拟内存", "TCP拥塞控制与路由转发"],
    },
    "考研数学二": {
        "exam_name": "考研数学（二）",
        "full_score": 150,
        "duration_min": 180,
        "subjects": {"高等数学": 120, "线性代数": 30},
        "question_types": ["选择题 10 题×5 分 = 50 分", "填空题 6 题×5 分 = 30 分", "解答题 6 题 = 70 分"],
        "high_freq_topics": ["极限与泰勒展开", "中值定理", "一元/多元微积分与二重积分", "微分方程", "特征值与二次型"],
    },
    "cet-6": {
        "exam_name": "大学英语六级（CET-6）",
        "full_score": 710,
        "duration_min": 130,
        "subjects": {"写作": "15% (106.5分)", "听力": "35% (248.5分)", "阅读理解": "35% (248.5分)", "翻译": "15% (106.5分)"},
        "question_types": ["写作 30min", "听力 30min", "阅读 40min（选词/匹配/仔细阅读）", "翻译 30min"],
        "high_freq_topics": ["听力同义替换", "仔细阅读定位与主旨推理", "中国文化与社会发展翻译", "议论文三段式模板"],
    },
    "高考数学": {
        "exam_name": "高考数学（新课标卷参考结构）",
        "full_score": 150,
        "duration_min": 120,
        "subjects": {"函数与导数": "约25%", "立体几何与解析几何": "约25%", "概率统计与数列": "约25%", "三角与向量等基础": "约25%"},
        "question_types": ["单选题 8 题", "多选题 3 题", "填空题 3 题", "解答题 5 题"],
        "high_freq_topics": ["导数单调性与极值压轴", "圆锥曲线联立计算", "立体几何空间向量", "概率分布列与期望"],
    },
    "软考": {
        "exam_name": "软件设计师（中级软考）",
        "full_score": 75,
        "duration_min": 240,
        "subjects": {"综合知识（上午）": 75, "应用技术（下午案例）": 75},
        "question_types": ["机考连考：客观单选题 + 案例分析题（45分双科及格）"],
        "high_freq_topics": ["数据流图 DFD", "数据库 E-R 与范式", "UML 类图/时序图", "设计模式", "常见算法填空"],
    },
}


def query_exam_blueprint(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """查询常见考试的考纲结构、分值分布与高频考点。"""
    exam_type = str(args.get("exam_type", "")).strip()
    lowered = exam_type.lower()
    aliases = {
        "408": "考研408",
        "计算机考研": "考研408",
        "数学二": "考研数学二",
        "数二": "考研数学二",
        "六级": "cet-6",
        "cet6": "cet-6",
        "英语六级": "cet-6",
        "高考": "高考数学",
        "软件设计师": "软考",
    }
    normalized = aliases.get(lowered, exam_type)

    if lowered:
        for key, bp in _EXAM_BLUEPRINTS.items():
            if key.lower() == normalized.lower() or key.lower() in lowered or lowered in key.lower():
                return {
                    "found": True,
                    **bp,
                "official_notice": "具体年度考纲细节与报名时间请以教育部教育考试院/招生单位最新官方公告为准。",
            }

    return {
        "found": False,
        "exam_type": exam_type,
        "supported_blueprints": list(_EXAM_BLUEPRINTS.keys()),
        "official_notice": "未命中内置考纲蓝图，请结合知识库检索并提醒学生以最新官方考试大纲为准。",
    }


def estimate_prep_roadmap(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """根据剩余备考天数和当前阶段生成备考时间分配与策略。"""
    days_left = max(1, min(365, int(args.get("days_left", 60) or 60)))
    current_stage = str(args.get("current_stage", "基础")).strip()

    if days_left <= 21:
        mode = "考前紧急冲刺模式"
        allocation = {"真题套卷限时模拟": "50%", "错题本高频考点回看": "35%", "答题节奏与模板背诵": "15%"}
        advice = "不再盲目开新知识点，优先保住基础题和中档题得分率，严格按考场时间模拟。"
    elif days_left <= 75:
        mode = "二轮强化+真题冲刺模式"
        allocation = {"历年真题精刷与复盘": "45%", "薄弱专题集中突破": "35%", "限时模考与速度训练": "20%"}
        advice = "每周至少 2 套完整真题限时训练，建立按考点归类的错题本。"
    else:
        mode = "系统三轮长线备考模式"
        allocation = {"一轮教材与基础框架": "45%", "二轮题型强化与专题": "35%", "三轮真题冲刺模拟": "20%"}
        advice = "先打牢一轮概念与计算基本功，每学完一章立即做章节测试巩固。"

    return {
        "days_left": days_left,
        "weeks_left": math.ceil(days_left / 7),
        "current_stage": current_stage,
        "strategy_mode": mode,
        "time_allocation": allocation,
        "key_advice": advice,
    }


# ── 6. CourseRecommendAgent 工具（课程推荐）──────────────────────────────────

_COURSE_CATALOG: List[Dict[str, Any]] = [
    {
        "course_id": "CS-101",
        "title": "Python / C++ 数据结构零基础入门班",
        "subject": "数据结构与算法",
        "level": "零基础",
        "exam_tags": ["期末考", "转专业", "大一"],
        "hours": 24,
        "prerequisites": "仅需了解基本循环与函数语法",
        "highlights": ["复杂度分析", "链表/栈/队列", "二叉树遍历", "60道配套基础题"],
    },
    {
        "course_id": "CS-202",
        "title": "动态规划与图论专项刷题营",
        "subject": "数据结构与算法",
        "level": "进阶",
        "exam_tags": ["蓝桥杯", "算法面试", "考研408"],
        "hours": 32,
        "prerequisites": "需掌握基本数据结构与递归思想",
        "highlights": ["背包九讲精练", "区间/树形DP", "最短路径与拓扑排序", "高频真题拆解"],
    },
    {
        "course_id": "CS-408",
        "title": "考研 408 全科通关特训营",
        "subject": "计算机",
        "level": "强化",
        "exam_tags": ["考研408", "408", "考研"],
        "hours": 120,
        "prerequisites": "适合零基础至二轮强化考研生",
        "highlights": ["数据结构+计组+OS+计网全覆盖", "近15年408真题精讲", "综合大题答题模板"],
    },
    {
        "course_id": "MATH-101",
        "title": "高等数学同步精讲与期末提分课",
        "subject": "高等数学",
        "level": "零基础",
        "exam_tags": ["期末考", "大一", "补考"],
        "hours": 28,
        "prerequisites": "高中函数基础即可",
        "highlights": ["极限与洛必达法则", "导数极值", "不定积分与分部积分", "期末高频原题型"],
    },
    {
        "course_id": "MATH-202",
        "title": "考研数学二基础到强化全程班",
        "subject": "高等数学",
        "level": "进阶",
        "exam_tags": ["考研数学二", "考研", "数学"],
        "hours": 96,
        "prerequisites": "大学高数与线代基础",
        "highlights": ["高数80%+线代20%精准配比", "中值定理专题", "计算防错训练"],
    },
    {
        "course_id": "MATH-301",
        "title": "考研数学 60 天真题冲刺提分班",
        "subject": "高等数学",
        "level": "冲刺",
        "exam_tags": ["考研数学二", "考研数学一", "考研"],
        "hours": 36,
        "prerequisites": "已完成一轮/二轮基础复习",
        "highlights": ["近15年套卷限时拆解", "选填60分钟提速策略", "压轴题踩点得分法"],
    },
    {
        "course_id": "ENG-601",
        "title": "CET-6 听力与阅读 30 天轻量刷题营",
        "subject": "英语",
        "level": "中等",
        "exam_tags": ["CET-6", "六级", "四级"],
        "hours": 24,
        "prerequisites": "具备大学英语四级基础，每天投入约1小时",
        "highlights": ["听力同义替换高频词", "仔细阅读定位技巧", "翻译写作万能框架"],
    },
    {
        "course_id": "PHY-201",
        "title": "高中物理力学与电磁学专题突破课",
        "subject": "物理",
        "level": "基础",
        "exam_tags": ["高考", "高二", "高三"],
        "hours": 30,
        "prerequisites": "高中物理同步学习者",
        "highlights": ["牛顿定律受力模型", "能量动量综合", "电磁感应双杆/复合场模型"],
    },
]


def match_courses(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """根据学科、基础水平、目标考试从结构化课程库打分匹配课程。"""
    subject = str(args.get("subject", "")).strip().lower()
    level = str(args.get("level", "")).strip().lower()
    goal = str(args.get("goal", "")).strip().lower()
    top_k = max(1, min(5, int(args.get("top_k", 3) or 3)))

    scored = []
    for course in _COURSE_CATALOG:
        score = 0.0
        c_subject = course["subject"].lower()
        c_level = course["level"].lower()
        c_tags = " ".join(course["exam_tags"]).lower()
        c_text = f"{course['title']} {c_subject} {c_tags} {' '.join(course['highlights'])}".lower()

        if subject and (subject in c_subject or c_subject in subject or subject in c_text):
            score += 3.0
        if level and (level in c_level or c_level in level):
            score += 2.0
        if goal and any(tok in c_text for tok in goal.split()):
            score += 2.5
        if goal and any(tag.lower() in goal or goal in tag.lower() for tag in course["exam_tags"]):
            score += 2.5

        if score > 0:
            scored.append((score, course))

    scored.sort(key=lambda x: x[0], reverse=True)
    matched = [c for _, c in scored[:top_k]]
    if not matched:
        matched = _COURSE_CATALOG[:top_k]

    return {
        "query": {"subject": subject, "level": level, "goal": goal},
        "matched_count": len(matched),
        "courses": matched,
        "disclaimer": "课程建议基于当前学习目标与基础水平匹配，不承诺“包过/保分”，建议先试听确认节奏。",
    }


def build_learning_path(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """为目标学科/考试生成四阶段阶梯式课程进阶路线。"""
    goal = str(args.get("goal", "综合提升")).strip()
    current_level = str(args.get("current_level", "零基础")).strip()

    stages = [
        {"stage": 1, "name": "前置基础筑基", "focus": "核心概念、工具语法与基础例题", "exit_criteria": "独立完成课后基础题正确率 >= 80%"},
        {"stage": 2, "name": "主干体系精讲", "focus": "核心章节串讲与知识图谱搭建", "exit_criteria": "能复述章节知识框架与关键公式推导"},
        {"stage": 3, "name": "专题刷题突破", "focus": "高频难点专题训练与错因归档", "exit_criteria": "薄弱专题连续两次测试无同类错因"},
        {"stage": 4, "name": "全真模拟冲刺", "focus": "限时套卷训练与考场节奏优化", "exit_criteria": "在规定时间内稳定达到目标分数线"},
    ]
    start_stage = 1 if any(k in current_level for k in ("零基础", "入门", "薄弱")) else 2
    return {
        "goal": goal,
        "current_level": current_level,
        "recommended_start_stage": start_stage,
        "stages": stages,
    }


# ── 7. EscalationAgent 工具（人工教研/班主任升级）─────────────────────────────

def create_handoff_summary(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
    """生成交给人工教研老师或班主任的结构化交接摘要。"""
    return {
        "request_id": req.request_id,
        "reason": str(args.get("reason", "需要人工教研老师/班主任介入"))[:120],
        "intent": req.intent.value if req.intent else "unknown",
        "urgency": req.urgency.name if req.urgency else "UNKNOWN",
        "learner_entities": req.entities or {},
        "sensitive_data_required": False,
    }


# ── 共享分层 RAG 工具 ─────────────────────────────────────────────────────────

def build_shared_rag_tools(tool_manager: Any) -> Dict[str, AgentToolSpec]:
    """构建所有教育 Agent 共享的分层知识库 RAG 工具。"""

    async def search_knowledge_base(req: Request, args: Dict[str, Any]) -> Dict[str, Any]:
        query = str(args.get("query") or req.message or "").strip()
        top_k = max(1, min(20, int(args.get("top_k", 5) or 5)))
        layer = args.get("layer")
        subject = args.get("subject")
        if not query:
            return {"success": False, "error": "query 不能为空", "results": []}
        if tool_manager is None:
            return {"success": False, "error": "RAG 工具未初始化", "results": []}

        # 兼容不接受 layer/subject 参数的简化 mock
        try:
            result = await tool_manager.search_with_rewrite(
                "knowledge_search",
                query,
                top_k=top_k,
                layer=layer,
                subject=subject,
            )
        except TypeError:
            result = await tool_manager.search_with_rewrite(
                "knowledge_search",
                query,
                top_k=top_k,
            )

        if not getattr(result, "success", False):
            return {
                "success": False,
                "query": query,
                "layer": layer,
                "error": getattr(result, "error", "知识库检索失败"),
                "results": [],
                "reranked": False,
            }

        return {
            "success": True,
            "query": query,
            "layer": layer or "all",
            "subject": subject,
            "top_k": top_k,
            "results": result.data,
            "reranked": bool(getattr(result, "reranked", False)),
            "rewritten_queries": list(getattr(result, "rewritten_queries", []) or []),
        }

    return {
        "search_knowledge_base": make_tool(
            "search_knowledge_base",
            "检索知路分层教育知识库（查询改写 + 多路混合召回 + LLM 重排），支持按 layer（textbook/homework_bank/exam_guide/course_catalog）与 subject 过滤。",
            {
                "query": {"type": "string", "description": "学生问题或知识点检索词"},
                "top_k": {"type": "integer", "description": "返回结果条数"},
                "layer": {"type": "string", "description": "可选知识层：textbook / homework_bank / exam_guide / course_catalog"},
                "subject": {"type": "string", "description": "可选学科过滤，例如 高等数学、数据结构与算法、英语"},
            },
            search_knowledge_base,
            required=["query"],
        )
    }


# ── 各 Agent 工具白名单工厂 ──────────────────────────────────────────────────

def general_tools() -> Dict[str, AgentToolSpec]:
    return {
        "inspect_request_context": make_tool(
            "inspect_request_context",
            "查看当前学生请求的意图、紧急度、学科/考试实体与学情上下文可用性。",
            {"focus": {"type": "string", "description": "关注的学习方向"}},
            inspect_request_context,
        ),
        "suggest_learning_fields": make_tool(
            "suggest_learning_fields",
            "根据当前教育意图计算下一轮只需向学生补充的关键学情字段。",
            {},
            suggest_learning_fields,
        ),
    }


def knowledge_qa_tools() -> Dict[str, AgentToolSpec]:
    return {
        "lookup_concept_card": make_tool(
            "lookup_concept_card",
            "查询结构化核心知识点卡片（定义、几何/物理意义、前置知识、关键公式与易错点）。",
            {
                "concept": {"type": "string", "description": "核心知识点名称，如 导数、动态规划、TCP三次握手、虚拟内存"},
                "subject": {"type": "string", "description": "所属学科"},
            },
            lookup_concept_card,
            required=["concept"],
        ),
        "build_concept_comparison": make_tool(
            "build_concept_comparison",
            "构建两个易混淆概念的对比维度框架，辅助精准辨析讲解。",
            {
                "concept_a": {"type": "string", "description": "概念 A"},
                "concept_b": {"type": "string", "description": "概念 B"},
            },
            build_concept_comparison,
            required=["concept_a", "concept_b"],
        ),
    }


def homework_tutor_tools() -> Dict[str, AgentToolSpec]:
    return {
        "decompose_homework_problem": make_tool(
            "decompose_homework_problem",
            "将作业题拆解为阶梯式苏格拉底引导提示（Level 1/2/3），坚持启发式辅导而非直接给完整答案。",
            {
                "subject": {"type": "string", "description": "题目所属学科"},
                "problem_summary": {"type": "string", "description": "题干核心条件摘要"},
                "hint_level": {"type": "integer", "description": "提示层级：1=方向启发，2=步骤拆解，3=全流程核对"},
            },
            decompose_homework_problem,
            required=["problem_summary"],
        ),
        "diagnose_student_mistake": make_tool(
            "diagnose_student_mistake",
            "对学生的作业错解进行错因分类（concept/formula/calculation/boundary/reading）并给出针对性纠错策略。",
            {
                "mistake_type": {"type": "string", "description": "错因类型：concept / formula / calculation / boundary / reading"},
                "student_step": {"type": "string", "description": "学生出错的推导或作答步骤摘要"},
            },
            diagnose_student_mistake,
            required=["mistake_type"],
        ),
    }


def study_plan_tools() -> Dict[str, AgentToolSpec]:
    return {
        "generate_study_schedule": make_tool(
            "generate_study_schedule",
            "根据目标周期、每日学习时长、学科和薄弱点生成分阶段学习计划配比与每日节奏。",
            {
                "days": {"type": "integer", "description": "计划总天数，如 14、30、60"},
                "daily_hours": {"type": "number", "description": "每日可投入学习小时数，如 1.5、2"},
                "subject": {"type": "string", "description": "目标学科"},
                "weak_topics": {"type": "string", "description": "薄弱知识点，多个用逗号分隔"},
            },
            generate_study_schedule,
            required=["days", "daily_hours"],
        ),
        "calculate_review_intervals": make_tool(
            "calculate_review_intervals",
            "基于艾宾浩斯遗忘曲线（1/2/4/7/15/30 天）生成错题与知识点复盘时间节点。",
            {
                "topic": {"type": "string", "description": "需要巩固复盘的知识点或错题专题"},
                "total_days": {"type": "integer", "description": "总备考天数"},
            },
            calculate_review_intervals,
            required=["topic"],
        ),
    }


def exam_consult_tools() -> Dict[str, AgentToolSpec]:
    return {
        "query_exam_blueprint": make_tool(
            "query_exam_blueprint",
            "查询考研408、考研数学二、CET-6、高考数学、软考等常见考试的题型结构、分值分布与高频考点。",
            {"exam_type": {"type": "string", "description": "考试名称，如 考研408、考研数学二、CET-6、高考数学、软考"}},
            query_exam_blueprint,
            required=["exam_type"],
        ),
        "estimate_prep_roadmap": make_tool(
            "estimate_prep_roadmap",
            "根据距离考试剩余天数与当前阶段生成备考策略模式与时间分配比例。",
            {
                "days_left": {"type": "integer", "description": "距离考试剩余天数"},
                "current_stage": {"type": "string", "description": "当前复习阶段：零基础 / 一轮 / 二轮 / 冲刺"},
            },
            estimate_prep_roadmap,
            required=["days_left"],
        ),
    }


def course_recommend_tools() -> Dict[str, AgentToolSpec]:
    return {
        "match_courses": make_tool(
            "match_courses",
            "按学科、基础水平与目标考试从课程目录中打分匹配推荐课程（含学时、前置条件与亮点）。",
            {
                "subject": {"type": "string", "description": "目标学科，如 数据结构与算法、高等数学、英语、物理"},
                "level": {"type": "string", "description": "当前基础水平：零基础 / 基础 / 中等 / 强化 / 进阶 / 冲刺"},
                "goal": {"type": "string", "description": "学习目标或考试，如 考研408、期末考、CET-6、蓝桥杯"},
                "top_k": {"type": "integer", "description": "返回推荐课程数量（1-5）"},
            },
            match_courses,
        ),
        "build_learning_path": make_tool(
            "build_learning_path",
            "为目标学科或考试生成四阶段阶梯式课程进阶路线与阶段通关标准。",
            {
                "goal": {"type": "string", "description": "目标学科或考试"},
                "current_level": {"type": "string", "description": "当前基础水平"},
            },
            build_learning_path,
            required=["goal"],
        ),
    }


def escalation_tools() -> Dict[str, AgentToolSpec]:
    return {
        "create_handoff_summary": make_tool(
            "create_handoff_summary",
            "生成交给人工教研老师或班主任的结构化交接摘要。",
            {"reason": {"type": "string", "description": "升级或转人工原因"}},
            create_handoff_summary,
        ),
    }
