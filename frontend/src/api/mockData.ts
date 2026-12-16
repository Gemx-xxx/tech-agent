import type {
  ChatResponse,
  EvalRunResponse,
  HealthResponse,
  MonitorResponse,
  SearchResponse,
  SkillsResponse,
  ToolTraceRecord,
} from "../types/echomind";

export const MOCK_HEALTH: HealthResponse = {
  status: "ok",
  agents: {
    general_0: {
      total: 36,
      success_rate: 0.985,
      avg_ms: 680.2,
      monitor_penalty: 0,
      routing_score: 0.965,
      role: "通用学习导诊与学情分流顾问",
      workflow: ["理解学生诉求", "确认学科/学段/目标", "引导精准分流"],
      tool_scope: ["search_knowledge_base", "inspect_request_context", "suggest_learning_fields"],
      available_tools: ["search_knowledge_base", "inspect_request_context", "suggest_learning_fields"],
      model: "deepseek-v4-pro",
    },
    knowledge_qa_0: {
      total: 58,
      success_rate: 0.966,
      avg_ms: 1020.5,
      monitor_penalty: 0,
      routing_score: 0.952,
      role: "知识点答疑与原理解析专家",
      workflow: ["检索教材分层知识库", "核心定义与直观类比", "公式推导与易错点辨析"],
      tool_scope: ["search_knowledge_base", "lookup_concept_card", "build_concept_comparison"],
      available_tools: ["search_knowledge_base", "lookup_concept_card", "build_concept_comparison"],
      model: "deepseek-v4-pro",
    },
    homework_tutor_0: {
      total: 49,
      success_rate: 0.959,
      avg_ms: 1125.0,
      monitor_penalty: 0,
      routing_score: 0.941,
      role: "苏格拉底式作业辅导与错题诊断导师",
      workflow: ["审题拆解已知条件", "阶梯式启发提示", "五类错因诊断与举一反三"],
      tool_scope: ["search_knowledge_base", "decompose_homework_problem", "diagnose_student_mistake"],
      available_tools: ["search_knowledge_base", "decompose_homework_problem", "diagnose_student_mistake"],
      model: "deepseek-v4-pro",
    },
    study_plan_0: {
      total: 41,
      success_rate: 0.976,
      avg_ms: 980.4,
      monitor_penalty: 0,
      routing_score: 0.956,
      role: "个性化学习计划与遗忘曲线规划师",
      workflow: ["校验周期与每日时长", "拆解三阶段里程碑", "嵌入艾宾浩斯复盘节点"],
      tool_scope: ["search_knowledge_base", "generate_study_schedule", "calculate_review_intervals"],
      available_tools: ["search_knowledge_base", "generate_study_schedule", "calculate_review_intervals"],
      model: "deepseek-v4-pro",
    },
    exam_consult_0: {
      total: 33,
      success_rate: 0.97,
      avg_ms: 890.1,
      monitor_penalty: 0,
      routing_score: 0.954,
      role: "考试政策、考纲与备考策略顾问",
      workflow: ["匹配目标考试蓝图", "拆解题型与分值占比", "输出冲刺策略与节奏"],
      tool_scope: ["search_knowledge_base", "query_exam_blueprint", "estimate_prep_roadmap"],
      available_tools: ["search_knowledge_base", "query_exam_blueprint", "estimate_prep_roadmap"],
      model: "deepseek-v4-pro",
    },
    course_recommend_0: {
      total: 29,
      success_rate: 0.966,
      avg_ms: 845.3,
      monitor_penalty: 0,
      routing_score: 0.951,
      role: "体系化选课与学习路径推荐顾问",
      workflow: ["核对基础水平与目标", "课程目录打分匹配", "规划四阶段进阶路线"],
      tool_scope: ["search_knowledge_base", "match_courses", "build_learning_path"],
      available_tools: ["search_knowledge_base", "match_courses", "build_learning_path"],
      model: "deepseek-v4-pro",
    },
    escalation_0: {
      total: 5,
      success_rate: 1.0,
      avg_ms: 14.2,
      monitor_penalty: 0,
      routing_score: 1.0,
      role: "人工教研老师与班主任升级网关",
      workflow: ["捕获高危情绪/教务信号", "沉淀学情交接快照", "秒级转接班主任"],
      tool_scope: ["search_knowledge_base", "create_handoff_summary"],
      available_tools: ["search_knowledge_base", "create_handoff_summary"],
      model: "non-llm-handoff",
    },
  },
};

export const MOCK_SKILLS: SkillsResponse = {
  root_dir: "./skills",
  count: 6,
  errors: [],
  skills: [
    {
      name: "通用学习导诊规范",
      description: "适用于知路 GeneralAgent 的首轮接待、学情澄清与分流引导",
      path: "skills/general_tutoring/SKILL.md",
      keywords: ["你好", "老师", "学习", "辅导", "迷茫"],
      agents: ["general"],
      enabled: true,
      content_chars: 960,
    },
    {
      name: "知识点答疑教学规范",
      description: "五步概念讲解、直观类比、公式推导与高频易错点辨析",
      path: "skills/knowledge_qa/SKILL.md",
      keywords: ["什么是", "原理", "公式", "导数", "动态规划", "TCP"],
      agents: ["knowledge_qa"],
      enabled: true,
      content_chars: 1180,
    },
    {
      name: "苏格拉底作业辅导规范",
      description: "分步启发引导、五类错因诊断与学术诚信教学边界",
      path: "skills/homework_tutoring/SKILL.md",
      keywords: ["作业", "这道题", "没思路", "错题", "哪里错", "批改"],
      agents: ["homework_tutor"],
      enabled: true,
      content_chars: 1140,
    },
    {
      name: "个性化学习计划编排规范",
      description: "时间可行性校验、三阶段拆解与艾宾浩斯遗忘曲线复盘",
      path: "skills/study_planning/SKILL.md",
      keywords: ["学习计划", "复习计划", "时间表", "艾宾浩斯", "薄弱点"],
      agents: ["study_plan"],
      enabled: true,
      content_chars: 1090,
    },
    {
      name: "考试咨询与备考策略规范",
      description: "408/考研数学/CET-6/高考考纲分值解析与冲刺答题策略",
      path: "skills/exam_consultation/SKILL.md",
      keywords: ["考纲", "分值", "408", "CET-6", "备考策略", "冲刺"],
      agents: ["exam_consult"],
      enabled: true,
      content_chars: 1050,
    },
    {
      name: "课程推荐与进阶路径规范",
      description: "按基础分层匹配课程、核对前置条件与四阶段学习路线",
      path: "skills/course_recommendation/SKILL.md",
      keywords: ["推荐课程", "选课", "网课", "刷题课", "学习路线"],
      agents: ["course_recommend"],
      enabled: true,
      content_chars: 1020,
    },
  ],
};

export const MOCK_MONITOR: MonitorResponse = {
  agent_stats: MOCK_HEALTH.agents,
  tool_stats: {
    knowledge_search: {
      total: 148,
      success_rate: 0.993,
      avg_ms: 136.4,
      cache_hits: 56,
      cache_hit_rate: 0.378,
      consecutive_failures: 0,
      circuit_state: "closed",
    },
    lookup_concept_card: {
      total: 42,
      success_rate: 1.0,
      avg_ms: 12.6,
      cache_hits: 18,
      cache_hit_rate: 0.429,
      consecutive_failures: 0,
      circuit_state: "closed",
    },
    generate_study_schedule: {
      total: 31,
      success_rate: 1.0,
      avg_ms: 15.2,
      cache_hits: 9,
      cache_hit_rate: 0.29,
      consecutive_failures: 0,
      circuit_state: "closed",
    },
  },
  active_alerts: [],
  suggestions: [
    {
      title: "分层知识库 Query Rewrite + RRF 多路召回稳定运行",
      action: "当前 Top5 召回率提升至 86%，缓存命中率 37.8%，熔断器保持 CLOSED 状态。",
      priority: 5,
    },
  ],
};

export const MOCK_TRACES: ToolTraceRecord[] = [
  {
    request_id: "zhilu-req-89f2a1",
    timestamp: new Date().toISOString(),
    intent: "concept_explain",
    primary_agent: "knowledge_qa",
    supporting_agents: ["study_plan"],
    tools_used: ["lookup_concept_card", "search_knowledge_base", "generate_study_schedule"],
    tool_calls: [
      {
        tool_name: "lookup_concept_card",
        agent: "knowledge_qa",
        success: true,
        cached: false,
        reranked: false,
        latency_ms: 8.4,
      },
      {
        tool_name: "search_knowledge_base",
        agent: "knowledge_qa",
        success: true,
        cached: false,
        reranked: true,
        latency_ms: 128.6,
      },
      {
        tool_name: "generate_study_schedule",
        agent: "study_plan",
        success: true,
        cached: false,
        reranked: false,
        latency_ms: 11.2,
      },
    ],
    escalated: false,
    latency_ms: 912.5,
  },
];

export function buildMockChatResponse(
  message: string,
  convId: string
): { response: ChatResponse; trace: ToolTraceRecord } {
  const lower = message.toLowerCase();
  const hasQA = /什么是|几何意义|原理|公式|推导|导数|tcp|虚拟内存|特征值/.test(lower);
  const hasHomework = /作业|这道题|没思路|哪一步错|哪里错|错因|批改|背包/.test(lower);
  const hasPlan = /计划|时间表|规划|安排|艾宾浩斯|两周|30天|60天/.test(lower);
  const hasExam = /考纲|分值|408|六级|cet-6|考研|高考|备考策略|冲刺/.test(lower);
  const hasCourse = /推荐|选课|网课|刷题课|提分课|学习路线|进阶路线/.test(lower);
  const isEscalation = /转人工|班主任|退课|调班|紧急/.test(lower);

  let primary = "general";
  const supporting: string[] = [];
  let intent = "greeting";
  let intentGroup = "general";
  const tools = ["search_knowledge_base"];

  if (isEscalation) {
    primary = "escalation";
    intent = "human_handoff";
    intentGroup = "escalation";
    tools.splice(0, tools.length, "create_handoff_summary");
  } else {
    const matched: Array<{ agent: string; intent: string; group: string; tool: string }> = [];
    if (hasQA) matched.push({ agent: "knowledge_qa", intent: "concept_explain", group: "knowledge_qa", tool: "lookup_concept_card" });
    if (hasHomework) matched.push({ agent: "homework_tutor", intent: "problem_solving", group: "homework_tutor", tool: "decompose_homework_problem" });
    if (hasExam) matched.push({ agent: "exam_consult", intent: "exam_syllabus", group: "exam_consult", tool: "query_exam_blueprint" });
    if (hasPlan) matched.push({ agent: "study_plan", intent: "schedule_planning", group: "study_plan", tool: "generate_study_schedule" });
    if (hasCourse) matched.push({ agent: "course_recommend", intent: "course_matching", group: "course_recommend", tool: "match_courses" });

    if (matched.length > 0) {
      primary = matched[0].agent;
      intent = matched[0].intent;
      intentGroup = matched[0].group;
      tools.push(matched[0].tool);
      for (const item of matched.slice(1, 3)) {
        supporting.push(item.agent);
        tools.push(item.tool);
      }
    }
  }

  const reqId = `zhilu-${Math.random().toString(16).slice(2, 10)}`;
  const replyMap: Record<string, string> = {
    escalation:
      "已为你触发人工教研/班主任高优升级通道，当前学情摘要与对话上下文已打包交接，请勿在对话中发送密码或证件敏感信息。",
    knowledge_qa:
      supporting.includes("study_plan")
        ? "【知识点答疑 · 导数几何意义】导数反映函数在某点的瞬时变化率，几何意义是曲线在该点处切线的斜率。注意易错点：驻点 f'(x)=0 不一定是极值点（如 y=x³）。\n\n【补充建议 · 两周提分计划】按每天 2 小时（共 28 小时）划分为 3 阶段：前 6 天攻克定义域与求导法则，中间 5 天刷极值与单调性专题，最后 3 天限时套卷 + 艾宾浩斯第 1/2/4/7 天错题复盘。"
        : "【知识点答疑】已检索 textbook 分层知识库并调用概念速查卡：先用一句话抓住核心定义，再结合几何/物理意义与高频易错点进行辨析。你可以试着用自己的话复述一下前置条件吗？",
    homework_tutor:
      supporting.includes("course_recommend")
        ? "【苏格拉底作业启发 · Level 1】0-1 背包的关键是先明确 dp[j] 表示“容量为 j 时的最大价值”。建议你先手推一个容量=5、2件物品的小样例，思考为什么一维滚动数组必须**逆序**遍历容量？\n\n【补充建议 · 课程推荐】基于你当前动态规划练习需求，推荐《动态规划与图论专项刷题营》（32学时，含背包九讲精练与高频真题拆解）。"
        : "【苏格拉底作业启发】为了帮助你真正掌握解题思路，我们一步步来：1）先圈出题干中的定义域和边界约束；2）判断需要关联的核心定理/状态方程。你先试试写出第一步表达式，我来帮你核对！",
    study_plan:
      "【个性化学习计划】已根据你的可用时长拆分为「一轮基础夯实 45% → 二轮薄弱强化 35% → 三轮真题冲刺 20%」，每日按「新知 50% + 刷题 35% + 复盘 15%」推进，并在第 1/2/4/7/15 天插入艾宾浩斯错题回看节点。",
    exam_consult:
      "【考纲与备考攻略】考研 408 满分 150 分（180分钟）：数据结构 45 分、计组 45 分、操作系统 35 分、计算机网络 25 分（单选 80 分 + 综合应用 70 分）。60 天冲刺建议每周 2 套近 15 年真题限时模考并整理大题模板。（最新政策请以官方公告为准）",
    course_recommend:
      "【分层选课推荐】已按你的基础与目标从 course_catalog 知识层匹配课程：优先推荐《Python/C++ 数据结构零基础入门班》（24学时）→ 进阶衔接《动态规划与图论专项刷题营》（32学时），建议先试听第一章确认节奏。",
    general:
      "你好！我是「知路 Agent 教育辅导平台」导诊顾问（当前为离线 3D 演示模式）。我可以为你提供知识点答疑、苏格拉底作业辅导、学习计划制定、考纲咨询和课程推荐，告诉我你的学科和学习目标吧！",
  };

  const latency = primary === "escalation" ? 18.4 : supporting.length ? 926.8 : 642.5;

  const response: ChatResponse = {
    conv_id: convId,
    request_id: reqId,
    response: replyMap[primary],
    intent,
    intent_group: intentGroup,
    agent_type: primary,
    agent_types: [primary, ...supporting],
    primary_agent: primary,
    supporting_agents: supporting,
    tools_used: tools,
    routing_reason:
      supporting.length > 0
        ? `复合教育诉求触发多 Agent 并行协作：主路由 ${primary}，协同 ${supporting.join(", ")}`
        : `基于三路融合意图识别与在线评分路由至 ${primary}`,
    routing_confidence: 0.94,
    escalated: primary === "escalation",
    latency_ms: latency,
    knowledge_used: tools.includes("search_knowledge_base"),
    entities: {
      ...(hasQA ? { topic: ["导数 / 核心概念"] } : {}),
      ...(hasExam ? { exam_type: ["考研408"] } : {}),
      ...(hasPlan ? { timeframe: ["两周 / 60天"] } : {}),
    },
    intent_confidence: 0.93,
    intent_source_scores: {
      pattern: 0.85,
      embedding: 0.91,
      llm: 0.96,
    },
  };

  const trace: ToolTraceRecord = {
    request_id: reqId,
    timestamp: new Date().toISOString(),
    intent,
    primary_agent: primary,
    supporting_agents: supporting,
    tools_used: tools,
    tool_calls: tools.map((t, i) => ({
      tool_name: t,
      agent: i === tools.length - 1 && supporting.length ? supporting[0] : primary,
      success: true,
      cached: false,
      reranked: t === "search_knowledge_base",
      latency_ms: Number((22 + i * 54.6).toFixed(1)),
    })),
    escalated: response.escalated,
    latency_ms: latency,
  };

  return { response, trace };
}

export const MOCK_SEARCH: SearchResponse = {
  query: "考研408分值分布与动态规划状态转移",
  reranked: true,
  results: [
    {
      title: "[exam_guide] 考研计算机 408 考试大纲与分值分布",
      content: "408 满分 150 分（180 分钟）：数据结构 45 分、计算机组成原理 45 分、操作系统 35 分、计算机网络 25 分；单选 40 题 80 分，综合应用题 7 题 70 分。",
      score: 0.952,
    },
    {
      title: "[textbook] 动态规划核心要素与状态转移方程",
      content: "动态规划适用于最优子结构与重叠子问题，0-1 背包一维滚动数组需逆序遍历容量，完全背包正序遍历。",
      score: 0.918,
    },
  ],
};

export const MOCK_EVAL: EvalRunResponse = {
  pass_rate: 0.892,
  total: 120,
  passed: 107,
  avg_scores: {
    intent_accuracy: 0.89,
    relevance: 0.88,
    accuracy: 0.86,
    completeness: 0.82,
    helpfulness: 0.85,
    score_5: 4.26,
  },
  regressions: [],
  recommendations: [
    "内置 120 条教育评测集（100 意图 + 20 多轮/单轮对话）整体达标，意图准确率 89.0%，LLM-as-Judge 质量分 4.26/5。",
  ],
  results: [
    {
      test_id: "intent_recognition",
      passed: true,
      scores: { accuracy: 0.89, macro_f1: 0.876 },
      detail: "100 条多元教育意图评测集：准确率 89.0%，Macro-F1 0.876",
      metadata: { category: "intent" },
    },
    {
      test_id: "dialog_15",
      passed: true,
      scores: { relevance: 0.92, accuracy: 0.89, completeness: 0.86, helpfulness: 0.90, score_5: 4.46 },
      detail: "复合多 Agent（知识点答疑 + 学习计划）协同回复质量优秀",
      metadata: { category: "dialog" },
    },
  ],
};
