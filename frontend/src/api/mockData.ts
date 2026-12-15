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
      total: 42,
      success_rate: 0.976,
      avg_ms: 820.4,
      monitor_penalty: 0,
      routing_score: 0.96,
      role: "通用接待与分诊专员",
      workflow: ["识别基础诉求", "检索标准 FAQ", "引导精准分流"],
      tool_scope: ["search_knowledge_base", "get_order_status"],
      available_tools: ["search_knowledge_base", "get_order_status"],
      model: "deepseek-v4-pro",
    },
    technical_0: {
      total: 31,
      success_rate: 0.935,
      avg_ms: 1180.2,
      monitor_penalty: 0,
      routing_score: 0.92,
      role: "技术诊断与排障工程师",
      workflow: ["提取错误码与设备环境", "调用日志与错误码工具", "输出分级修复方案"],
      tool_scope: ["search_knowledge_base", "lookup_error_code", "check_service_health"],
      available_tools: ["search_knowledge_base", "lookup_error_code", "check_service_health"],
      model: "deepseek-v4-pro",
    },
    billing_0: {
      total: 27,
      success_rate: 0.963,
      avg_ms: 940.0,
      monitor_penalty: 0,
      routing_score: 0.94,
      role: "账单退款与对账顾问",
      workflow: ["核验订单号与扣款流水", "匹配退款政策 Skill", "生成处理时效说明"],
      tool_scope: ["search_knowledge_base", "check_billing_fields", "query_refund_policy"],
      available_tools: ["search_knowledge_base", "check_billing_fields", "query_refund_policy"],
      model: "deepseek-v4-pro",
    },
    escalation_0: {
      total: 6,
      success_rate: 1.0,
      avg_ms: 18.5,
      monitor_penalty: 0,
      routing_score: 1.0,
      role: "人工升级与高优工单网关",
      workflow: ["捕获高危/投诉信号", "冻结上下文快照", "秒级转接人工坐席"],
      tool_scope: ["create_escalation_ticket"],
      available_tools: ["create_escalation_ticket"],
      model: "non-llm-handoff",
    },
  },
};

export const MOCK_SKILLS: SkillsResponse = {
  root_dir: "./skills",
  count: 3,
  errors: [],
  skills: [
    {
      name: "general_customer_service",
      description: "通用客服接待、礼貌话术与基础分诊规范",
      path: "skills/general_customer_service/SKILL.md",
      keywords: ["你好", "咨询", "怎么用", "订单", "会员"],
      agents: ["general"],
      enabled: true,
      content_chars: 1240,
    },
    {
      name: "technical_support",
      description: "登录异常、401/500 错误码与客户端崩溃分级排查 SOP",
      path: "skills/technical_support/SKILL.md",
      keywords: ["401", "报错", "崩溃", "登录", "闪退", "超时"],
      agents: ["technical"],
      enabled: true,
      content_chars: 1890,
    },
    {
      name: "billing_support",
      description: "重复扣款、7天无理由退款与增值税发票开具合规边界",
      path: "skills/billing_support/SKILL.md",
      keywords: ["退款", "扣款", "发票", "账单", "续费"],
      agents: ["billing"],
      enabled: true,
      content_chars: 1620,
    },
  ],
};

export const MOCK_MONITOR: MonitorResponse = {
  agent_stats: MOCK_HEALTH.agents,
  tool_stats: {
    knowledge_search: {
      total: 84,
      success_rate: 0.988,
      avg_ms: 142.3,
      cache_hits: 29,
      cache_hit_rate: 0.345,
      consecutive_failures: 0,
      circuit_state: "CLOSED",
    },
    lookup_error_code: {
      total: 24,
      success_rate: 0.958,
      avg_ms: 68.7,
      cache_hits: 9,
      cache_hit_rate: 0.375,
      consecutive_failures: 0,
      circuit_state: "CLOSED",
    },
    check_billing_fields: {
      total: 19,
      success_rate: 1.0,
      avg_ms: 52.1,
      cache_hits: 4,
      cache_hit_rate: 0.21,
      consecutive_failures: 0,
      circuit_state: "CLOSED",
    },
  },
  active_alerts: [],
  suggestions: [
    {
      title: "knowledge_search 缓存命中率 34.5%",
      action: "当前 RAG 语义检索与重排延迟稳定在 142ms，可保持 300s TTL 缓存配置。",
      priority: 5,
    },
  ],
};

export const MOCK_TRACES: ToolTraceRecord[] = [
  {
    request_id: "demo-req-89f2a1",
    timestamp: new Date().toISOString(),
    intent: "technical_login",
    primary_agent: "technical",
    supporting_agents: ["billing"],
    tools_used: ["lookup_error_code", "search_knowledge_base", "check_billing_fields"],
    tool_calls: [
      {
        tool_name: "lookup_error_code",
        agent: "technical",
        success: true,
        cached: true,
        reranked: false,
        latency_ms: 12.4,
      },
      {
        tool_name: "search_knowledge_base",
        agent: "technical",
        success: true,
        cached: false,
        reranked: true,
        latency_ms: 138.6,
      },
      {
        tool_name: "check_billing_fields",
        agent: "billing",
        success: true,
        cached: false,
        reranked: false,
        latency_ms: 48.2,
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
  const hasTech = /401|500|登录|报错|崩溃|闪退|error|login/.test(lower);
  const hasBilling = /退款|扣款|发票|账单|支付|订单|refund|billing/.test(lower);
  const isEscalation = /人工|投诉|转接|马上|紧急/.test(lower);

  let primary = "general";
  const supporting: string[] = [];
  let intent = "query";
  let intentGroup = "general";
  const tools = ["search_knowledge_base"];

  if (isEscalation) {
    primary = "escalation";
    intent = "human_handoff";
    intentGroup = "escalation";
    tools.splice(0, tools.length, "create_escalation_ticket");
  } else if (hasTech && hasBilling) {
    primary = "technical";
    supporting.push("billing");
    intent = "technical_login";
    intentGroup = "technical";
    tools.push("lookup_error_code", "check_billing_fields");
  } else if (hasTech) {
    primary = "technical";
    intent = "technical_login";
    intentGroup = "technical";
    tools.push("lookup_error_code");
  } else if (hasBilling) {
    primary = "billing";
    intent = "refund";
    intentGroup = "billing";
    tools.push("check_billing_fields");
  }

  const reqId = `demo-${Math.random().toString(16).slice(2, 10)}`;
  const replyMap: Record<string, string> = {
    escalation:
      "已为您触发高优先级人工升级通道，当前完整会话上下文与实体摘要已同步至人工坐席队列，请稍候片刻。",
    technical:
      supporting.length > 0
        ? "【技术诊断】检测到您同时遇到登录异常与扣款问题：1) 401 状态通常由 Token 过期或时钟偏移引起，建议刷新会话凭证后重试；\n\n【补充说明 · 账单顾问】关于重复扣款，请提供订单号与两笔扣款时间，系统将在核验后 1-3 个工作日内原路退回。"
        : "【技术诊断】已定位到相关错误码排查方案：建议先清除本地过期 Token 缓存并校验系统时间同步；若仍出现 401/异常，请提供请求 Trace ID 以便进一步定位。",
    billing:
      "【账单与退款说明】根据平台 7 天无理由及重复扣款处理规范，请确认您的订单号与支付渠道。核验重复流水后将优先为您发起原路退款（通常 1-3 个工作日到账）。",
    general:
      "您好！我是 EchoMind 智能客服中枢（当前处于离线 3D 演示模式）。已通过三路意图识别与知识库检索为您完成分诊，请问还有哪些具体问题需要协助？",
  };

  const latency = primary === "escalation" ? 24.6 : supporting.length ? 948.2 : 684.5;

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
        ? `复合意图触发多 Agent 并行协作：主路由 ${primary}，协同 ${supporting.join(", ")}`
        : `基于三路融合意图识别与在线评分路由至 ${primary}`,
    routing_confidence: 0.94,
    escalated: primary === "escalation",
    latency_ms: latency,
    knowledge_used: tools.includes("search_knowledge_base"),
    entities: {
      ...(hasTech ? { error_code: ["401"] } : {}),
      ...(hasBilling ? { topic: ["退款/扣款"] } : {}),
    },
    intent_confidence: 0.935,
    intent_source_scores: {
      rule: 0.88,
      embedding: 0.92,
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
      cached: i === 0 && t === "lookup_error_code",
      reranked: t === "search_knowledge_base",
      latency_ms: Number((45 + i * 62.3).toFixed(1)),
    })),
    escalated: response.escalated,
    latency_ms: latency,
  };

  return { response, trace };
}

export const MOCK_SEARCH: SearchResponse = {
  query: "退款与 401 登录异常",
  reranked: true,
  results: [
    {
      title: "退款与重复扣款处理规范",
      content: "重复扣款经财务流水核验确认后，将在 1-3 个工作日内原路退回原支付账户；7 天内未核销订单支持一键自助退款。",
      score: 0.942,
    },
    {
      title: "常见鉴权错误码 401 排查手册",
      content: "HTTP 401 表示身份凭证失效或签名过期，请重新登录刷新 Access Token，并检查设备本地时间误差是否在 5 分钟内。",
      score: 0.896,
    },
  ],
};

export const MOCK_EVAL: EvalRunResponse = {
  pass_rate: 0.917,
  total: 12,
  passed: 11,
  avg_scores: {
    relevance: 0.93,
    accuracy: 0.91,
    completeness: 0.88,
    helpfulness: 0.92,
  },
  regressions: [],
  recommendations: [
    "复合跨领域提问的完整性（0.88）略低于单域提问，建议继续丰富并行协作响应合并提示词。",
  ],
  results: [
    {
      test_id: "intent_01",
      passed: true,
      scores: { accuracy: 1.0 },
      detail: "预期 technical_login，实际 technical_login",
      metadata: { category: "intent" },
    },
    {
      test_id: "dialog_01",
      passed: true,
      scores: { relevance: 0.95, accuracy: 0.92, completeness: 0.9, helpfulness: 0.94 },
      detail: "多 Agent 协同回复准确且可执行",
      metadata: { category: "dialog" },
    },
  ],
};
