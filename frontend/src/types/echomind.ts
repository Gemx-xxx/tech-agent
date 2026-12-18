export type AgentKey =
  | "general"
  | "knowledge_qa"
  | "homework_tutor"
  | "study_plan"
  | "exam_consult"
  | "course_recommend"
  | "escalation"
  | string;

export type KnowledgeLayerKey =
  | "textbook"
  | "homework_bank"
  | "exam_guide"
  | "course_catalog";

export interface AgentStat {
  total: number;
  success_rate: number;
  avg_ms: number;
  monitor_penalty: number;
  routing_score: number;
  role: string;
  workflow: string[];
  tool_scope: string[];
  available_tools: string[];
  model: string;
}

export interface HealthResponse {
  status: string;
  platform?: string;
  agents: Record<string, AgentStat>;
}

export interface ChatRequest {
  message: string;
  user_id: string;
  conv_id?: string | null;
}

export interface ChatResponse {
  conv_id: string;
  request_id: string;
  response: string;
  intent: string;
  intent_group: string;
  agent_type: string;
  agent_types: string[];
  primary_agent: string;
  supporting_agents: string[];
  tools_used: string[];
  routing_reason: string;
  routing_confidence: number;
  escalated: boolean;
  latency_ms: number;
  knowledge_used: boolean;
  knowledge_layer?: string | null;
  entities: Record<string, string[]>;
  intent_confidence: number;
  intent_source_scores: Record<string, number>;
}

export interface ToolCallDetail {
  tool_name?: string;
  agent?: string;
  success?: boolean;
  fallback_used?: boolean;
  cached?: boolean;
  reranked?: boolean;
  latency_ms?: number;
  error?: string | null;
  params?: Record<string, unknown>;
}

export interface ToolTraceRecord {
  request_id: string;
  timestamp: string;
  intent: string | null;
  primary_agent: string | null;
  supporting_agents: string[];
  tools_used: string[];
  tool_calls: ToolCallDetail[];
  escalated: boolean;
  latency_ms: number;
}

export interface ToolTraceResponse {
  request_id: string;
  found: boolean;
  trace: ToolTraceRecord | Record<string, never>;
}

export interface RecentToolTracesResponse {
  items: ToolTraceRecord[];
}

export interface SkillSummary {
  name: string;
  description: string;
  path: string;
  keywords: string[];
  agents: string[];
  enabled: boolean;
  content_chars: number;
}

export interface SkillsResponse {
  root_dir: string;
  count: number;
  skills: SkillSummary[];
  errors: string[];
}

export interface ToolStat {
  total?: number;
  success_rate?: number;
  avg_ms?: number;
  cache_hits?: number;
  cache_hit_rate?: number;
  consecutive_failures?: number;
  circuit_state?: string;
  [key: string]: unknown;
}

export interface AlertItem {
  severity: string;
  metric: string;
  message: string;
  value: number;
  threshold: number;
  resolved?: boolean;
  timestamp?: string;
}

export interface SuggestionItem {
  title: string;
  action: string;
  priority: number;
}

export interface MonitorResponse {
  agent_stats: Record<string, AgentStat>;
  tool_stats: Record<string, ToolStat>;
  active_alerts: AlertItem[];
  suggestions: SuggestionItem[];
}

export interface SearchHit {
  title?: string;
  content?: string;
  layer?: string;
  subject?: string;
  score?: number;
  rrf_score?: number;
  recall_paths?: string[];
  chunk_index?: number;
  total_chunks?: number;
  fallback?: boolean;
  error?: string;
  metadata?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface SearchResponse {
  query: string;
  layer?: string;
  subject?: string | null;
  rewritten_queries?: string[];
  results: SearchHit[];
  reranked: boolean;
}

export interface EmbeddingInfo {
  provider: string;
  model: string;
  dim: number;
  base_url?: string | null;
  remote_enabled: boolean;
  cache_size: number;
  cache_hits: number;
  remote_calls: number;
  fallback_calls: number;
}

export interface KnowledgeBackendInfo {
  backend: "milvus" | "memory_fallback" | string;
  milvus_uri?: string | null;
  collection: string;
  hybrid_search: boolean;
  partition_key: string;
  dense_index: string;
  sparse_index: string;
  embedding?: EmbeddingInfo;
}

export interface KnowledgeStatsResponse {
  total_chunks: number;
  layers?: Record<string, number>;
  backend?: KnowledgeBackendInfo;
}

export interface KnowledgeAddDoc {
  title: string;
  content: string;
  layer?: KnowledgeLayerKey | string;
  subject?: string;
}

export interface KnowledgeMutationResponse {
  message: string;
  added_chunks: number;
  total_chunks: number;
  layers?: Record<string, number>;
}

export interface EvalCaseResult {
  test_id: string;
  passed: boolean;
  scores: Record<string, number>;
  detail: string;
  metadata: Record<string, unknown>;
}

export interface EvalRunPayload {
  intent_cases?: Array<{ message: string; expected_intent: string }>;
  dialog_cases?: Array<{ question?: string; turns?: string[] }>;
  sample_size?: number;
}

export interface EvalRunResponse {
  dataset_size?: number;
  pass_rate: number;
  total: number;
  passed: number;
  avg_scores: Record<string, number>;
  regressions: string[];
  recommendations: string[];
  results: EvalCaseResult[];
}
