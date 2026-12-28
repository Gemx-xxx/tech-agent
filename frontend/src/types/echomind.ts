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
  orchestration?: string;
  agents: Record<string, AgentStat>;
}

export interface DecomposedSubTask {
  task_id: string;
  agent: string;
  sub_query: string;
  depends_on: string[];
  include_raw_material?: boolean;
  is_primary?: boolean;
}

export interface ChatRequest {
  message: string;
  user_id: string;
  conv_id?: string | null;
  require_human_approval?: boolean;
  thread_id?: string | null;
}

export interface ChatResumeRequest {
  thread_id: string;
  approved: boolean;
  note?: string;
  redirect_agent?: string | null;
}

export interface SessionTaskState {
  status: "idle" | "active" | "completed" | string;
  goal: string;
  success_criteria: string;
  hard_constraints: string[];
  current_step: string;
  completed_items: string[];
  todo_items: string[];
  open_questions: string[];
  key_artifacts: string[];
  active_agent: string;
  turn_count: number;
  version?: number;
  updated_at: string;
}

export interface TaskStateResponse {
  user_id: string;
  conv_id: string;
  found: boolean;
  task_state: SessionTaskState | null;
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
  // LangGraph / Reflexion / Security / Task Decompose 扩展字段
  graph_trace?: string[];
  interrupted?: boolean;
  interrupt_payload?: Record<string, unknown> | null;
  thread_id?: string;
  reflexion_retried?: boolean;
  recalled_lessons?: string[];
  reflection_lesson?: string;
  quality_passed?: boolean;
  security_blocked?: boolean;
  security_block_category?: string;
  decomposed_subtasks?: DecomposedSubTask[];
  task_state?: SessionTaskState | null;
}

export interface ChatStreamEvent {
  event: "node" | "interrupt" | "final" | string;
  node?: string;
  data?: ChatResponse | Record<string, unknown>;
  payload?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface GraphMermaidResponse {
  engine: string;
  nodes: string[];
  mermaid: string;
}

export interface FeedbackRequest {
  request_id?: string;
  conv_id?: string;
  user_id?: string;
  message: string;
  assistant_reply?: string;
  helpful: boolean;
  failure_reason?: string;
  comment?: string;
  expected_intent?: string | null;
  lesson?: string | null;
  primary_agent?: string | null;
  subject?: string;
}

export interface FeedbackResponse {
  accepted: boolean;
  helpful: boolean;
  bad_case_id: string | null;
  priority?: string;
  frequency?: number;
  learned_intent: boolean;
}

export interface BadCaseRecord {
  case_id: string;
  timestamp: string;
  priority: "P0" | "P1" | "P2" | string;
  trigger_source: string;
  failure_reason: string;
  user_id_hash?: string;
  conv_id: string;
  request_id: string;
  message: string;
  intent: string | null;
  primary_agent: string | null;
  supporting_agents: string[];
  first_draft_response: string;
  final_response: string;
  fix_instruction: string;
  lesson: string;
  graph_trace: string[];
  tools_used: string[];
  status: "pending" | "verified" | "fixed" | "dismissed" | string;
  frequency: number;
  expected_intent?: string | null;
  reviewer_note?: string;
}

export interface BadCaseStats {
  total?: number;
  unique_cases?: number;
  total_occurrences?: number;
  by_priority?: Record<string, number>;
  by_status?: Record<string, number>;
  by_reason?: Record<string, number>;
  store_path?: string;
  [key: string]: unknown;
}

export interface BadCaseListResponse {
  stats: BadCaseStats;
  items: BadCaseRecord[];
}

export interface BadCaseVerifyRequest {
  status: "verified" | "fixed" | "dismissed";
  expected_intent?: string | null;
  lesson?: string | null;
  promote_lesson?: boolean;
  reviewer_note?: string;
  subject?: string;
}

export interface BadCaseVerifyResponse {
  case_id: string;
  status: string;
  learned_intent: boolean;
  promoted_lesson_id: string | null;
  lesson?: string;
  record?: BadCaseRecord;
}

export interface ReflectionLessonItem {
  id?: string;
  lesson_id?: string;
  agent_type: string;
  subject: string;
  query_pattern: string;
  failure_reason: string;
  lesson: string;
  verified: boolean;
  hit_count: number;
  score?: number;
  created_at: string;
}

export interface ReflectionsListResponse {
  backend: {
    backend: string;
    collection?: string;
    count?: number;
  };
  items: ReflectionLessonItem[];
}

export interface ToolCallDetail {
  tool_name?: string;
  agent?: string;
  agent_type?: string;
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
  interrupted?: boolean;
  reflexion_retried?: boolean;
  quality_passed?: boolean;
  graph_trace?: string[];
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
  promote_baseline?: boolean | null;
}

export interface EvalRunResponse {
  dataset_size?: number;
  pass_rate: number;
  total: number;
  passed: number;
  avg_scores: Record<string, number>;
  regressions: string[];
  recommendations: string[];
  baseline_updated?: boolean;
  history_file?: string | null;
  results: EvalCaseResult[];
}

export interface EvalBaselinePromoteResponse {
  promoted: boolean;
  timestamp: string;
  pass_rate: number;
  avg_scores: Record<string, number>;
  history_file?: string | null;
}
