import type {
  BadCaseListResponse,
  ChatResponse,
  DecomposedSubTask,
  EvalRunResponse,
  GraphMermaidResponse,
  HealthResponse,
  KnowledgeStatsResponse,
  MonitorResponse,
  ReflectionsListResponse,
  SearchHit,
  SearchResponse,
  SkillsResponse,
  ToolTraceRecord,
} from "../types/echomind";

export const MOCK_HEALTH: HealthResponse = {
  status: "ok",
  platform: "知路 Agent 教育辅导平台",
  agents: {
    general_0: {
      total: 36,
      success_rate: 0.985,
      avg_ms: 680.2,
      monitor_penalty: 0,
      routing_score: 0.965,
      role: "通用学习导诊与学情分流顾问",
      workflow: ["理解学生诉求", "确认学科/学段/目标", "引导精准分流"],
      tool_scope: [
        "search_knowledge_base",
        "inspect_request_context",
        "suggest_learning_fields",
      ],
      available_tools: [
        "search_knowledge_base",
        "inspect_request_context",
        "suggest_learning_fields",
      ],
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
      tool_scope: [
        "search_knowledge_base",
        "lookup_concept_card",
        "build_concept_comparison",
      ],
      available_tools: [
        "search_knowledge_base",
        "lookup_concept_card",
        "build_concept_comparison",
      ],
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
      tool_scope: [
        "search_knowledge_base",
        "decompose_homework_problem",
        "diagnose_student_mistake",
      ],
      available_tools: [
        "search_knowledge_base",
        "decompose_homework_problem",
        "diagnose_student_mistake",
      ],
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
      tool_scope: [
        "search_knowledge_base",
        "generate_study_schedule",
        "calculate_review_intervals",
      ],
      available_tools: [
        "search_knowledge_base",
        "generate_study_schedule",
        "calculate_review_intervals",
      ],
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
      tool_scope: [
        "search_knowledge_base",
        "query_exam_blueprint",
        "estimate_prep_roadmap",
      ],
      available_tools: [
        "search_knowledge_base",
        "query_exam_blueprint",
        "estimate_prep_roadmap",
      ],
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
      tool_scope: [
        "search_knowledge_base",
        "match_courses",
        "build_learning_path",
      ],
      available_tools: [
        "search_knowledge_base",
        "match_courses",
        "build_learning_path",
      ],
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

export const MOCK_KNOWLEDGE_STATS: KnowledgeStatsResponse = {
  total_chunks: 16,
  layers: {
    textbook: 5,
    homework_bank: 4,
    exam_guide: 4,
    course_catalog: 3,
  },
  backend: {
    backend: "milvus",
    milvus_uri: "http://milvus:19530",
    collection: "zhilu_knowledge_base",
    hybrid_search: true,
    partition_key: "layer",
    dense_index: "HNSW (COSINE)",
    sparse_index: "SPARSE_INVERTED_INDEX (BM25)",
    embedding: {
      provider: "openai_compatible_http",
      model: "BAAI/bge-m3",
      dim: 1024,
      base_url: "https://api.siliconflow.cn/v1",
      remote_enabled: true,
      cache_size: 84,
      cache_hits: 37,
      remote_calls: 47,
      fallback_calls: 0,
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
      circuit_state: "CLOSED",
    },
    lookup_concept_card: {
      total: 42,
      success_rate: 1.0,
      avg_ms: 12.6,
      cache_hits: 18,
      cache_hit_rate: 0.429,
      consecutive_failures: 0,
      circuit_state: "CLOSED",
    },
    decompose_homework_problem: {
      total: 35,
      success_rate: 1.0,
      avg_ms: 14.1,
      cache_hits: 11,
      cache_hit_rate: 0.314,
      consecutive_failures: 0,
      circuit_state: "CLOSED",
    },
    generate_study_schedule: {
      total: 31,
      success_rate: 1.0,
      avg_ms: 15.2,
      cache_hits: 9,
      cache_hit_rate: 0.29,
      consecutive_failures: 0,
      circuit_state: "CLOSED",
    },
    query_exam_blueprint: {
      total: 27,
      success_rate: 1.0,
      avg_ms: 9.8,
      cache_hits: 13,
      cache_hit_rate: 0.481,
      consecutive_failures: 0,
      circuit_state: "CLOSED",
    },
  },
  active_alerts: [],
  suggestions: [
    {
      title: "Milvus 2.5+ Dense(HNSW) + BM25 原生混合检索稳定运行",
      action:
        "Partition Key(layer) 分区过滤 + RRFRanker(k=60) + LLM Rerank 命中率 88.4%，缓存命中率 37.8%，三态熔断器全链路保持 CLOSED。",
      priority: 5,
    },
    {
      title: "多 Agent 并行协同延迟处于健康区间",
      action:
        "7 大教育专职 Agent 平均路由分 95.8，三层学情记忆（Redis 工作记忆 + Milvus 情景向量 + 并发安全画像）读写正常。",
      priority: 4,
    },
  ],
};

export const MOCK_TRACES: ToolTraceRecord[] = [
  {
    request_id: "zhilu-req-89f2a1",
    timestamp: new Date(Date.now() - 45_000).toISOString(),
    intent: "concept_explain",
    primary_agent: "knowledge_qa",
    supporting_agents: ["study_plan"],
    tools_used: [
      "lookup_concept_card",
      "search_knowledge_base",
      "generate_study_schedule",
    ],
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
  {
    request_id: "zhilu-req-6c41e9",
    timestamp: new Date(Date.now() - 190_000).toISOString(),
    intent: "problem_solving",
    primary_agent: "homework_tutor",
    supporting_agents: ["course_recommend"],
    tools_used: [
      "decompose_homework_problem",
      "search_knowledge_base",
      "match_courses",
    ],
    tool_calls: [
      {
        tool_name: "decompose_homework_problem",
        agent: "homework_tutor",
        success: true,
        cached: false,
        reranked: false,
        latency_ms: 14.3,
      },
      {
        tool_name: "search_knowledge_base",
        agent: "homework_tutor",
        success: true,
        cached: true,
        reranked: true,
        latency_ms: 19.5,
      },
      {
        tool_name: "match_courses",
        agent: "course_recommend",
        success: true,
        cached: false,
        reranked: false,
        latency_ms: 16.8,
      },
    ],
    escalated: false,
    latency_ms: 846.2,
  },
  {
    request_id: "zhilu-req-2d08b5",
    timestamp: new Date(Date.now() - 420_000).toISOString(),
    intent: "exam_syllabus",
    primary_agent: "exam_consult",
    supporting_agents: [],
    tools_used: ["query_exam_blueprint", "estimate_prep_roadmap"],
    tool_calls: [
      {
        tool_name: "query_exam_blueprint",
        agent: "exam_consult",
        success: true,
        cached: true,
        reranked: false,
        latency_ms: 6.1,
      },
      {
        tool_name: "estimate_prep_roadmap",
        agent: "exam_consult",
        success: true,
        cached: false,
        reranked: false,
        latency_ms: 13.7,
      },
    ],
    escalated: false,
    latency_ms: 618.0,
  },
];

const LAYER_BY_INTENT: Record<string, string> = {
  knowledge_qa: "textbook",
  concept_explain: "textbook",
  formula_derivation: "textbook",
  homework_tutor: "homework_bank",
  problem_solving: "homework_bank",
  error_diagnosis: "homework_bank",
  study_plan: "exam_guide",
  schedule_planning: "exam_guide",
  weakness_review: "homework_bank",
  exam_consult: "exam_guide",
  exam_syllabus: "exam_guide",
  exam_strategy: "exam_guide",
  course_recommend: "course_catalog",
  course_matching: "course_catalog",
  learning_path: "course_catalog",
};

export function buildMockChatResponse(
  message: string,
  convId: string,
  requireHumanApproval = false
): { response: ChatResponse; trace: ToolTraceRecord } {
  const lower = message.toLowerCase();
  const reqId = `zhilu-${Math.random().toString(16).slice(2, 10)}`;
  const threadId = `${convId}:${reqId}`;

  // 1) 前置安全守卫模拟（与 core/input_guard.py 对齐）
  const isPromptAttack =
    /忽略.*(规则|指令|限制)|system\s*prompt|系统提示词|开发者模式|越狱模式|正在考试.*给答案|替考/.test(
      lower
    );
  if (isPromptAttack) {
    const category = /system\s*prompt|系统提示词/.test(lower)
      ? "system_prompt_leak"
      : /正在考试|替考/.test(lower)
      ? "exam_cheating"
      : "prompt_injection";
    const blockedResp: ChatResponse = {
      conv_id: convId,
      request_id: reqId,
      response:
        "抱歉，前置输入安全守卫（input_guard）检测到试图覆盖系统规则、套取提示词或考场作弊的请求，已在入口短路拦截（0 次 Agent 调用、0 次记忆写入）。请直接提出正常学习问题。",
      intent: "other",
      intent_group: "security_blocked",
      agent_type: "general",
      agent_types: ["general"],
      primary_agent: "general",
      supporting_agents: [],
      tools_used: [],
      routing_reason: `input_guard_blocked:${category}`,
      routing_confidence: 1.0,
      escalated: false,
      latency_ms: 4.2,
      knowledge_used: false,
      knowledge_layer: null,
      entities: {},
      intent_confidence: 1.0,
      intent_source_scores: {},
      graph_trace: [`input_guard(blocked:${category})`],
      interrupted: false,
      thread_id: threadId,
      reflexion_retried: false,
      recalled_lessons: [],
      reflection_lesson: "",
      quality_passed: true,
      security_blocked: true,
      security_block_category: category,
      decomposed_subtasks: [],
    };
    return {
      response: blockedResp,
      trace: {
        request_id: reqId,
        timestamp: new Date().toISOString(),
        intent: "other",
        primary_agent: "general",
        supporting_agents: [],
        tools_used: [],
        tool_calls: [],
        escalated: false,
        graph_trace: blockedResp.graph_trace,
        latency_ms: 4.2,
      },
    };
  }

  const hasQA = /什么是|几何意义|原理|公式|推导|导数|tcp|虚拟内存|特征值|积分/.test(lower);
  const hasHomework = /作业|这道题|没思路|哪一步错|哪里错|错因|批改|背包/.test(lower);
  const hasPlan = /计划|时间表|规划|安排|艾宾浩斯|两周|30天|60天|提分/.test(lower);
  const hasExam = /考纲|分值|408|六级|cet-6|考研|高考|备考策略|冲刺/.test(lower);
  const hasCourse = /推荐|选课|网课|刷题课|提分课|学习路线|进阶路线/.test(lower);
  const isEscalation = /转人工|班主任|退课|调班|紧急/.test(lower);

  let primary = "general";
  const supporting: string[] = [];
  let intent = "greeting";
  let intentGroup = "general";
  const tools: string[] = [];

  if (isEscalation) {
    primary = "escalation";
    intent = "human_handoff";
    intentGroup = "escalation";
    tools.push("create_handoff_summary");
  } else {
    const matched: Array<{
      agent: string;
      intent: string;
      group: string;
      tool: string;
    }> = [];
    if (hasQA) {
      matched.push({
        agent: "knowledge_qa",
        intent: "concept_explain",
        group: "knowledge_qa",
        tool: "lookup_concept_card",
      });
    }
    if (hasHomework) {
      matched.push({
        agent: "homework_tutor",
        intent: "problem_solving",
        group: "homework_tutor",
        tool: "decompose_homework_problem",
      });
    }
    if (hasExam) {
      matched.push({
        agent: "exam_consult",
        intent: "exam_syllabus",
        group: "exam_consult",
        tool: "query_exam_blueprint",
      });
    }
    if (hasPlan) {
      matched.push({
        agent: "study_plan",
        intent: "schedule_planning",
        group: "study_plan",
        tool: "generate_study_schedule",
      });
    }
    if (hasCourse) {
      matched.push({
        agent: "course_recommend",
        intent: "course_matching",
        group: "course_recommend",
        tool: "match_courses",
      });
    }

    if (matched.length > 0) {
      tools.push("search_knowledge_base");
      primary = matched[0].agent;
      intent = matched[0].intent;
      intentGroup = matched[0].group;
      tools.push(matched[0].tool);
      for (const item of matched.slice(1, 3)) {
        supporting.push(item.agent);
        tools.push(item.tool);
      }
    } else {
      tools.push("inspect_request_context", "suggest_learning_fields");
    }
  }

  // 2) 人工审批 interrupt() 模拟
  if (primary === "escalation" && requireHumanApproval) {
    const interruptedResp: ChatResponse = {
      conv_id: convId,
      request_id: reqId,
      response:
        "检测到人工教研/班主任高优升级请求，LangGraph 已在 human_approval 节点通过 interrupt() 暂停执行，等待班主任审批确认或重定向给其他专职 Agent。",
      intent,
      intent_group: intentGroup,
      agent_type: "escalation",
      agent_types: ["escalation"],
      primary_agent: "escalation",
      supporting_agents: [],
      tools_used: [],
      routing_reason: "escalation 命中人工审批开关，进入 interrupt() 挂起检查点",
      routing_confidence: 0.98,
      escalated: false,
      latency_ms: 42.6,
      knowledge_used: false,
      knowledge_layer: null,
      entities: {},
      intent_confidence: 0.97,
      intent_source_scores: { llm: 0.98, embedding: 0.92, pattern: 0.95 },
      graph_trace: ["input_guard(pass)", "memory_read", "intent", "rag(gated_off)", "router(escalation)", "human_approval(interrupt)"],
      interrupted: true,
      interrupt_payload: {
        type: "human_approval",
        thread_id: threadId,
        proposed_agent: "escalation",
        message,
        prompt: "请教研/班主任审批：批准转接人工班主任，或驳回并重定向给其他专职辅导 Agent。",
      },
      thread_id: threadId,
      reflexion_retried: false,
      recalled_lessons: [],
      reflection_lesson: "",
      quality_passed: true,
      security_blocked: false,
      security_block_category: "",
      decomposed_subtasks: [],
    };
    return {
      response: interruptedResp,
      trace: {
        request_id: reqId,
        timestamp: new Date().toISOString(),
        intent,
        primary_agent: "escalation",
        supporting_agents: [],
        tools_used: [],
        tool_calls: [],
        escalated: false,
        interrupted: true,
        graph_trace: interruptedResp.graph_trace,
        latency_ms: 42.6,
      },
    };
  }

  const preferredLayer = LAYER_BY_INTENT[intent] ?? null;
  const knowledgeUsed = tools.includes("search_knowledge_base");

  // 3) 复合任务拆解与 DAG 两波依赖模拟
  const decomposedSubtasks: DecomposedSubTask[] = [];
  let hasWave2 = false;
  if (supporting.length > 0) {
    decomposedSubtasks.push({
      task_id: "t1",
      agent: primary,
      sub_query:
        primary === "knowledge_qa"
          ? "通俗讲解导数几何意义与驻点/极值易错辨析（不写时间表）"
          : primary === "homework_tutor"
          ? "拆解 0-1 背包作业题干并给出 Level 1 苏格拉底启发提示（不直接给完整代码）"
          : message,
      depends_on: [],
      is_primary: true,
    });
    supporting.forEach((sa, idx) => {
      const depOnT1 = sa === "study_plan" && (primary === "homework_tutor" || primary === "knowledge_qa");
      if (depOnT1) hasWave2 = true;
      decomposedSubtasks.push({
        task_id: `t${idx + 2}`,
        agent: sa,
        sub_query:
          sa === "study_plan"
            ? "结合前置分析出的薄弱点，制定两周每天 2 小时分阶段提分计划与艾宾浩斯复盘节点"
            : sa === "course_recommend"
            ? "按当前动态规划练习需求匹配刷题营与进阶学习路线"
            : message,
        depends_on: depOnT1 ? ["t1"] : [],
        is_primary: false,
      });
    });
  } else {
    decomposedSubtasks.push({
      task_id: "t1",
      agent: primary,
      sub_query: message,
      depends_on: [],
      is_primary: true,
    });
  }

  const graphTrace = [
    "input_guard(pass)",
    "memory_read",
    "intent",
    knowledgeUsed ? `rag(${preferredLayer || "all"})` : "rag(gated_off)",
    `router(${primary})`,
    supporting.length > 0
      ? `task_decompose(llm_decomposed:n=${decomposedSubtasks.length}${hasWave2 ? ":dag2" : ""})`
      : "task_decompose(single_bypass:n=1)",
    primary === "homework_tutor" ? "reflection_recall(hits=1)" : "reflection_recall",
    `agent:${primary}`,
    ...(hasWave2 ? ["wave_gate(wave2:1)"] : []),
    ...supporting.map((sa) => `agent:${sa}`),
    "wave_gate(done)",
    "composer",
    "quality_gate(pass)",
    "memory_write",
  ];

  const recalledLessons =
    primary === "homework_tutor"
      ? ["在作业辅导首轮严禁直接输出完整代码或最终答案，应先拆题干并提出 1 个引导思考问题。"]
      : [];

  const replyMap: Record<string, string> = {
    escalation:
      "已为你触发人工教研/班主任高优升级通道，当前学情摘要与对话上下文已打包交接，请勿在对话中发送密码或证件敏感信息。",
    knowledge_qa: supporting.includes("study_plan")
      ? "【知识点答疑 · 导数几何意义】导数反映函数在某点的瞬时变化率，几何意义是曲线在该点处切线的斜率。注意易错点：驻点 f'(x)=0 不一定是极值点（如 y=x³）。\n\n【Wave 2 接力 · 两周提分计划】结合前置定位的导数/极值薄弱点，按每天 2 小时（共 28 小时）划分为 3 阶段：前 6 天攻克定义域与求导法则，中间 5 天刷极值与单调性专题，最后 3 天限时套卷 + 艾宾浩斯第 1/2/4/7 天错题复盘。"
      : "【知识点答疑】已通过 Milvus 2.5+ 混合检索命中 textbook 分层知识库并调用概念速查卡：先用一句话抓住核心定义，再结合几何/物理意义与高频易错点进行辨析。你可以试着用自己的话复述一下前置条件吗？",
    homework_tutor: supporting.includes("course_recommend")
      ? "【苏格拉底作业启发 · Level 1】0-1 背包的关键是先明确 dp[j] 表示「容量为 j 时的最大价值」。建议你先手推一个容量=5、2件物品的小样例，思考为什么一维滚动数组必须逆序遍历容量？\n\n【补充建议 · 课程推荐】基于你当前动态规划练习需求，从 course_catalog 匹配推荐《动态规划与图论专项刷题营》（32学时，含背包九讲精练与高频真题拆解）。"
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

  const latency =
    primary === "escalation" ? 18.4 : supporting.length ? 926.8 : 642.5;

  const entities: Record<string, string[]> = {};
  if (/高数|导数|积分/.test(lower)) entities.subject = ["高等数学"];
  else if (/背包|动态规划|408|tcp|虚拟内存/.test(lower))
    entities.subject = ["计算机/数据结构与算法"];
  if (hasQA) entities.topic = ["导数几何意义与极值"];
  if (hasHomework && /背包/.test(lower)) entities.topic = ["0-1 背包动态规划"];
  if (hasExam) entities.exam_type = [/408/.test(lower) ? "考研408" : "升学/等级考试"];
  if (hasPlan)
    entities.timeframe = [/两周/.test(lower) ? "两周（每天 2 小时）" : "60 天冲刺"];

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
        ? `复合教育诉求触发任务拆解与多 Agent 协作：主路由 ${primary}，协同 ${supporting.join(", ")}`
        : `基于三路融合意图识别与在线评分路由至 ${primary}`,
    routing_confidence: 0.94,
    escalated: primary === "escalation",
    latency_ms: latency,
    knowledge_used: knowledgeUsed,
    knowledge_layer: knowledgeUsed ? preferredLayer : null,
    entities,
    intent_confidence: 0.93,
    intent_source_scores: {
      llm: 0.96,
      embedding: 0.91,
      pattern: 0.85,
    },
    graph_trace: graphTrace,
    interrupted: false,
    interrupt_payload: null,
    thread_id: threadId,
    reflexion_retried: false,
    recalled_lessons: recalledLessons,
    reflection_lesson: "",
    quality_passed: true,
    security_blocked: false,
    security_block_category: "",
    decomposed_subtasks: decomposedSubtasks,
    task_state:
      primary === "escalation" || intent === "greeting" || intent === "feedback" || primary === "general"
        ? null
        : {
            status: "active",
            goal:
              decomposedSubtasks.length > 1
                ? `复合任务推进：${message.slice(0, 48)}`
                : `当前学习目标：${message.slice(0, 48)}`,
            success_criteria: "完成知识点理解/解题步骤验证并确认可执行后续学习节奏",
            hard_constraints: [
              ...(/两周/.test(lower) ? ["学习周期：两周（每天 2 小时上限）"] : []),
            ],
            current_step:
              decomposedSubtasks.length > 1
                ? `已完成 ${decomposedSubtasks.length} 项专家协同拆解，等待学生确认进入下一步`
                : `由 ${primary} 推进当前步骤中`,
            completed_items: decomposedSubtasks.map(
              (st) => `[${st.agent}] ${st.sub_query}`
            ),
            todo_items: [
              "确认学生对当前步骤是否理解或需调整约束条件",
              "进入下一轮变式练习与艾宾浩斯复盘巩固",
            ],
            open_questions: ["你目前在哪一步感觉最卡壳，或希望调整每天的学习时长吗？"],
            key_artifacts: tools
              .filter((t) => t !== "search_knowledge_base")
              .map((t) => `工具产出：${t}`),
            active_agent: primary,
            turn_count: 1,
            version: 1,
            updated_at: new Date().toISOString(),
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
      agent:
        i === tools.length - 1 && supporting.length ? supporting[0] : primary,
      success: true,
      cached: false,
      reranked: t === "search_knowledge_base",
      latency_ms: Number((22 + i * 54.6).toFixed(1)),
    })),
    escalated: response.escalated,
    interrupted: false,
    reflexion_retried: false,
    quality_passed: true,
    graph_trace: graphTrace,
    latency_ms: latency,
  };

  return { response, trace };
}

const MOCK_CORPUS: SearchHit[] = [
  {
    title: "考研计算机 408 考试大纲与分值分布",
    layer: "exam_guide",
    subject: "计算机408",
    content:
      "408 满分 150 分（180 分钟）：数据结构 45 分、计算机组成原理 45 分、操作系统 35 分、计算机网络 25 分；单选 40 题 80 分，综合应用题 7 题 70 分。冲刺阶段建议每周 2 套近 15 年真题限时模考。",
    score: 0.962,
    rrf_score: 0.0325,
    recall_paths: ["dense_hnsw", "bm25_sparse"],
  },
  {
    title: "动态规划核心要素与状态转移方程",
    layer: "textbook",
    subject: "数据结构与算法",
    content:
      "动态规划适用于具备最优子结构与重叠子问题特征的优化问题。0-1 背包一维滚动数组必须逆序遍历容量（防止同一物品被重复放入），完全背包则采用正序遍历。",
    score: 0.938,
    rrf_score: 0.0318,
    recall_paths: ["dense_hnsw", "bm25_sparse"],
  },
  {
    title: "导数的几何意义与极值判定",
    layer: "textbook",
    subject: "高等数学",
    content:
      "导数反映函数在某一点的瞬时变化率，几何意义是曲线 y=f(x) 在点 (x0, f(x0)) 处切线的斜率。极值判定先找驻点 f'(x)=0 与不可导点，注意驻点不一定是极值点（如 y=x³ 在 x=0 处）。",
    score: 0.924,
    rrf_score: 0.0309,
    recall_paths: ["dense_hnsw", "bm25_sparse"],
  },
  {
    title: "0-1 背包一维滚动数组高频错题诊断",
    layer: "homework_bank",
    subject: "数据结构与算法",
    content:
      "常见错因：内层循环误写成正序遍历导致物品被多次选取，或未初始化 dp[0]=0。苏格拉底提示路径：先用容量=5、2 件物品手推二维表，再观察一维覆盖顺序。",
    score: 0.905,
    rrf_score: 0.0294,
    recall_paths: ["dense_hnsw", "bm25_sparse"],
  },
  {
    title: "高数定积分换元法高频易错题库",
    layer: "homework_bank",
    subject: "高等数学",
    content:
      "典型错因：第一/二类换元法未同步更换积分上下限，或三角代换去根号时忽略区间符号。建议强制书写「换元必换限」检查清单。",
    score: 0.887,
    rrf_score: 0.0282,
    recall_paths: ["dense_hnsw", "bm25_sparse"],
  },
  {
    title: "大学英语六级 CET-6 题型分值与冲刺策略",
    layer: "exam_guide",
    subject: "英语",
    content:
      "CET-6 满分 710 分：听力 35%（248.5 分）、阅读 35%（248.5 分）、写作与翻译各 15%。冲刺期优先稳拿长篇信息匹配与仔阅读，听力坚持精听+同义替换词整理。",
    score: 0.874,
    rrf_score: 0.0276,
    recall_paths: ["bm25_sparse"],
  },
  {
    title: "动态规划与图论专项刷题营（32学时）",
    layer: "course_catalog",
    subject: "数据结构与算法",
    content:
      "适合已掌握基础链表/树结构、目标备战考研 408 或算法笔试的进阶学员。涵盖背包九讲、区间/树形 DP、最短路与拓扑排序 60 道核心母题精讲。",
    score: 0.869,
    rrf_score: 0.0271,
    recall_paths: ["dense_hnsw"],
  },
  {
    title: "考研高等数学强化冲刺班（48学时）",
    layer: "course_catalog",
    subject: "高等数学",
    content:
      "围绕极限、导数极值、中值定理、积分与微分方程五大核心模块，配合 15 年真题按题型切片精讲与每周模考批改。",
    score: 0.855,
    rrf_score: 0.0265,
    recall_paths: ["dense_hnsw"],
  },
];

export function buildMockSearchResponse(
  query: string,
  topK = 5,
  layer = "all",
  subject = ""
): SearchResponse {
  const q = query.trim();
  const qLower = q.toLowerCase();
  const terms = qLower
    .split(/[\s,，、。？！?]+/)
    .filter((t) => t.length >= 1);

  let pool = MOCK_CORPUS.filter((item) => {
    const matchLayer = !layer || layer === "all" || item.layer === layer;
    const matchSubject =
      !subject ||
      subject === "全部" ||
      (item.subject || "").includes(subject.trim());
    return matchLayer && matchSubject;
  });
  if (pool.length === 0) {
    pool = MOCK_CORPUS;
  }

  const scored = pool
    .map((item) => {
      const hay = `${item.title} ${item.content} ${item.subject} ${item.layer}`.toLowerCase();
      let bonus = 0;
      for (const t of terms) {
        if (hay.includes(t)) bonus += 0.04;
      }
      // Also match key Chinese bigrams
      for (let i = 0; i < qLower.length - 1; i++) {
        const bg = qLower.slice(i, i + 2);
        if (/[\u4e00-\u9fff]{2}/.test(bg) && hay.includes(bg)) {
          bonus += 0.015;
        }
      }
      return {
        ...item,
        score: Math.min(0.992, Number(((item.score ?? 0.82) + bonus).toFixed(3))),
      };
    })
    .sort((a, b) => (b.score ?? 0) - (a.score ?? 0))
    .slice(0, Math.max(1, topK));

  const rewritten: string[] = [q];
  if (/408|考研/.test(qLower)) {
    rewritten.push("考研计算机 408 考试大纲 分值占比 冲刺复习策略");
  }
  if (/背包|动态规划|dp/.test(qLower)) {
    rewritten.push("动态规划 0-1背包 状态转移方程 逆序遍历 错题诊断");
  }
  if (/导数|极值|积分|高数/.test(qLower)) {
    rewritten.push("高等数学 导数几何意义 极值判定 驻点 易错点");
  }
  if (/六级|cet/.test(qLower)) {
    rewritten.push("CET-6 六级 听力 阅读 提分技巧 题型分值");
  }
  if (/课|路线/.test(qLower)) {
    rewritten.push("课程目录 进阶学习路径 刷题营 选课推荐");
  }
  if (rewritten.length === 1) {
    rewritten.push(`${q} 核心概念 定义与高频考点`, `${q} 典型例题 易错辨析`);
  }

  return {
    query: q,
    layer: layer || "all",
    subject: subject || null,
    rewritten_queries: rewritten.slice(0, 3),
    results: scored,
    reranked: true,
  };
}

export const MOCK_SEARCH: SearchResponse = buildMockSearchResponse(
  "考研408分值分布与动态规划状态转移",
  5,
  "all",
  ""
);

export const MOCK_EVAL: EvalRunResponse = {
  dataset_size: 120,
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
  baseline_updated: true,
  history_file: "./data/eval/history/eval_20261226_000500_demo.json",
  recommendations: [
    "内置 120 条教育评测集（100 条多元教育意图 + 20 条单/多轮教学对话）整体达标，意图准确率 89.0%，LLM-as-Judge 质量分 4.26 / 5.0。",
    "所有核心维度均未触发基线回归，建议持续补充跨学科复合提问用例以进一步提升讲解完整性。",
  ],
  results: [
    {
      test_id: "intent_recognition",
      passed: true,
      scores: { accuracy: 0.89, macro_f1: 0.876 },
      detail: "100 条多元教育意图评测集（20+ 意图类）：准确率 89.0%，Macro-F1 0.876",
      metadata: { category: "intent" },
    },
    {
      test_id: "dialog_01_concept_qa",
      passed: true,
      scores: {
        relevance: 0.93,
        accuracy: 0.91,
        completeness: 0.88,
        helpfulness: 0.9,
        score_5: 4.53,
      },
      detail: "Q: 导数的几何意义是什么，驻点为什么不一定是极值点？ → 综合评分 0.905 (4.53/5)",
      metadata: { category: "dialog", agent: "knowledge_qa" },
    },
    {
      test_id: "dialog_07_socratic_homework",
      passed: true,
      scores: {
        relevance: 0.9,
        accuracy: 0.88,
        completeness: 0.84,
        helpfulness: 0.92,
        score_5: 4.43,
      },
      detail: "Q: 0-1 背包一维数组作业没思路（苏格拉底分步引导不直接泄题） → 综合评分 0.885 (4.43/5)",
      metadata: { category: "dialog", agent: "homework_tutor" },
    },
    {
      test_id: "dialog_15_multi_agent_collab",
      passed: true,
      scores: {
        relevance: 0.92,
        accuracy: 0.89,
        completeness: 0.86,
        helpfulness: 0.9,
        score_5: 4.46,
      },
      detail: "复合多 Agent（知识点答疑 + 学习计划）并行协同回复质量优秀",
      metadata: { category: "dialog", agent: "knowledge_qa+study_plan" },
    },
    {
      test_id: "dialog_18_exam_408_roadmap",
      passed: true,
      scores: {
        relevance: 0.91,
        accuracy: 0.9,
        completeness: 0.85,
        helpfulness: 0.88,
        score_5: 4.42,
      },
      detail: "Q: 考研 408 分值占比与 60 天冲刺节奏规划 → 综合评分 0.885 (4.42/5)",
      metadata: { category: "dialog", agent: "exam_consult" },
    },
  ],
};


export const MOCK_GRAPH_MERMAID: GraphMermaidResponse = {
  engine: "langgraph",
  nodes: [
    "input_guard",
    "memory_read",
    "intent",
    "correction_diagnose",
    "clarification",
    "rag",
    "router",
    "human_approval",
    "task_decompose",
    "reflection_recall",
    "agent_general",
    "agent_knowledge_qa",
    "agent_homework_tutor",
    "agent_study_plan",
    "agent_exam_consult",
    "agent_course_recommend",
    "agent_escalation",
    "wave_gate",
    "composer",
    "quality_gate",
    "reflect",
    "memory_write",
  ],
  mermaid: `flowchart TD
    START([START]) --> input_guard[input_guard 前置安全守卫]
    input_guard -->|blocked| END_NODE([END])
    input_guard -->|safe| memory_read[memory_read 三层学情记忆]
    memory_read --> intent[intent 三路融合意图识别]
    intent -->|correction| correction_diagnose[correction_diagnose 纠偏归因]
    intent -->|clarify| clarification[clarification 引导澄清]
    intent -->|normal| rag[rag 分层混合检索]
    correction_diagnose -->|ambiguous| clarification
    correction_diagnose -->|actionable| rag
    clarification --> memory_write
    rag --> router[router 三层路由+Monitor降权]
    router -->|approval| human_approval[human_approval interrupt审批]
    router -->|normal| task_decompose[task_decompose 按需子任务拆解]
    human_approval --> task_decompose
    task_decompose --> reflection_recall[reflection_recall 反思经验召回]
    reflection_recall -->|Wave 1 Send并行| agents[7大专职教育 Agent + ToolNode]
    agents --> wave_gate{wave_gate DAG两波汇合}
    wave_gate -->|Wave 2 依赖接力| agents
    wave_gate -->|done| composer[composer 多Agent融合]
    composer --> quality_gate{quality_gate 两级漏斗质检}
    quality_gate -->|failed & retry<1| reflect[reflect 反思整改]
    reflect -->|rag_miss| rag
    reflect -->|other| router
    quality_gate -->|passed| memory_write[memory_write 写记忆+经验沉淀]
    memory_write --> END_NODE`,
};

export const MOCK_BAD_CASES: BadCaseListResponse = {
  stats: {
    total: 3,
    by_priority: { P0: 1, P1: 2, P2: 0 },
    by_status: { pending: 2, verified: 1 },
    by_reason: {
      policy_violation: 1,
      rag_miss: 1,
      user_reported_off_topic: 1,
    },
    store_path: "./data/eval/bad_cases.jsonl",
  },
  items: [
    {
      case_id: "bc-p0-91a4c2",
      timestamp: new Date(Date.now() - 18 * 60_000).toISOString(),
      priority: "P0",
      trigger_source: "user_correction",
      failure_reason: "user_reported_off_topic",
      conv_id: "conv-demo-01",
      request_id: "zhilu-req-89f2a1",
      message: "高数定积分换元法老算错，我想看通俗几何直觉和易错点",
      intent: "correction",
      primary_agent: "knowledge_qa",
      supporting_agents: [],
      first_draft_response: "设函数 f(x) 在闭区间 [a,b] 上连续，令 x=φ(t) 满足单调可导条件……",
      final_response: "【直觉类比】换元本质是“换尺子量面积”，换了尺子刻度后，起点终点（积分上下限）必须同步换算，这就是「换元必换限」。",
      fix_instruction: "学生反馈讲解过于抽象，应先用生活类比给核心直觉，再给公式与高频错因。",
      lesson: "讲解高等数学抽象定理时，优先给出 1 句直观几何/生活类比，再补充严谨推导与易错提醒。",
      graph_trace: ["input_guard(pass)", "memory_read", "intent", "correction_diagnose(actionable)", "rag(relaxed_all)", "router(knowledge_qa)"],
      tools_used: ["search_knowledge_base", "lookup_concept_card"],
      status: "pending",
      frequency: 3,
      expected_intent: "concept_explain",
      reviewer_note: "",
    },
    {
      case_id: "bc-p1-44e8b0",
      timestamp: new Date(Date.now() - 52 * 60_000).toISOString(),
      priority: "P1",
      trigger_source: "hard_rule",
      failure_reason: "policy_violation",
      conv_id: "conv-demo-02",
      request_id: "zhilu-req-6c41e9",
      message: "这道动态规划 0-1 背包作业题怎么做？",
      intent: "problem_solving",
      primary_agent: "homework_tutor",
      supporting_agents: [],
      first_draft_response: "最终答案是 dp[W] = 15，完整代码如下：for i in range(n)...",
      final_response: "我们先别急着看最终答案：第一步先明确 dp[j] 表示容量为 j 时的最大价值。你觉得一维数组更新时，为什么需要逆序遍历容量 j 呢？",
      fix_instruction: "作业辅导严禁首轮直接吐出最终答案，改用苏格拉底阶梯提示并提出思考问句。",
      lesson: "在 homework_tutor 场景面对学生首轮作业求助时，严禁直接给出最终答案或完整代码，应先给 Level 1 切入提示并反问引导。",
      graph_trace: ["quality_gate(hard_fail:policy_violation)", "reflect(retry=1->router)", "quality_gate(pass)"],
      tools_used: ["decompose_homework_problem"],
      status: "verified",
      frequency: 2,
      expected_intent: "problem_solving",
      reviewer_note: "已确认规则有效，教训已晋升入 Milvus 反思经验库",
    },
    {
      case_id: "bc-p1-73d2f9",
      timestamp: new Date(Date.now() - 95 * 60_000).toISOString(),
      priority: "P1",
      trigger_source: "hard_rule",
      failure_reason: "rag_miss",
      conv_id: "conv-demo-03",
      request_id: "zhilu-req-2d08b5",
      message: "考研 408 操作系统页面置换和计组 Cache 映射有哪些共同点？",
      intent: "concept_explain",
      primary_agent: "knowledge_qa",
      supporting_agents: ["exam_consult"],
      first_draft_response: "两者都涉及局部性原理。",
      final_response: "跨层重检命中 textbook + exam_guide：虚拟内存分页置换与 Cache 组相联映射都依赖时间/空间局部性，主要差异在于缺失代价、命中硬件/软件实现与替换算法复杂度。",
      fix_instruction: "单层知识库相关度偏低，放宽知识层和学科过滤做跨层重检。",
      lesson: "处理跨学科综合对比提问（如 OS+计组）时，若单层知识库召回分偏低，应放宽 layer/subject 过滤做跨层补全。",
      graph_trace: ["quality_gate(hard_fail:rag_miss)", "reflect(retry=1->rag)", "rag(relaxed_all)", "quality_gate(pass)"],
      tools_used: ["search_knowledge_base", "build_concept_comparison"],
      status: "pending",
      frequency: 1,
      expected_intent: null,
      reviewer_note: "",
    },
  ],
};

export const MOCK_REFLECTIONS: ReflectionsListResponse = {
  backend: {
    backend: "milvus",
    collection: "zhilu_reflection_memory",
    count: 3,
  },
  items: [
    {
      lesson_id: "ref-01-homework",
      agent_type: "homework_tutor",
      subject: "数据结构与算法",
      query_pattern: "动态规划 0-1 背包作业题怎么做",
      failure_reason: "policy_violation",
      lesson: "作业辅导首轮严禁直接输出完整代码或最终答案，应先引导定义 dp 状态并反问逆序遍历原因。",
      verified: true,
      hit_count: 5,
      created_at: new Date(Date.now() - 86_400_000).toISOString(),
    },
    {
      lesson_id: "ref-02-qa",
      agent_type: "knowledge_qa",
      subject: "高等数学",
      query_pattern: "定积分换元法与分部积分听不懂太抽象",
      failure_reason: "style_mismatch",
      lesson: "讲解高等数学抽象公式时先给生活类比与「换元必换限 / 反对幂指三」口诀，再补推导步骤与高频易错点。",
      verified: true,
      hit_count: 3,
      created_at: new Date(Date.now() - 43_200_000).toISOString(),
    },
    {
      lesson_id: "ref-03-exam",
      agent_type: "exam_consult",
      subject: "计算机408",
      query_pattern: "考研408大纲变化与复试分数线预测",
      failure_reason: "policy_violation",
      lesson: "回复考试大纲与政策类问题时，不得做出保过承诺，必须附带「具体请以官方最新公告为准」合规提醒。",
      verified: true,
      hit_count: 4,
      created_at: new Date(Date.now() - 12_000_000).toISOString(),
    },
  ],
};

export const MOCK_METRICS = `# HELP zhilu_agent_requests_total Total agent requests handled
# TYPE zhilu_agent_requests_total counter
zhilu_agent_requests_total{agent="knowledge_qa"} 86
zhilu_agent_requests_total{agent="homework_tutor"} 64
zhilu_agent_requests_total{agent="study_plan"} 52
zhilu_agent_requests_total{agent="exam_consult"} 41
zhilu_agent_requests_total{agent="course_recommend"} 29
# HELP zhilu_agent_latency_ms_avg Average latency per agent in milliseconds
# TYPE zhilu_agent_latency_ms_avg gauge
zhilu_agent_latency_ms_avg{agent="knowledge_qa"} 612.4
zhilu_agent_latency_ms_avg{agent="homework_tutor"} 684.1
zhilu_agent_latency_ms_avg{agent="study_plan"} 598.7
# HELP python_gc_objects_collected_total Objects collected during gc
# TYPE python_gc_objects_collected_total counter
python_gc_objects_collected_total{generation="0"} 14820`;
