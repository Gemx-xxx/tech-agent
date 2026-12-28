# 知路 Agent 教育辅导平台 (`teech-agent`)

[![ZhiLu CI/CD](https://github.com/Gemx-xxx/tech-agent/actions/workflows/ci-cd.yml/badge.svg?branch=integrate_langgraph_orchestration)](https://github.com/Gemx-xxx/tech-agent/actions/workflows/ci-cd.yml)

面向在线教育场景的多 Agent 智能辅导平台，基于 **Python + FastAPI + LangGraph + MCP + Redis + Milvus 2.5+ + Docker + Prometheus + React/Three.js** 构建，围绕**知识点答疑、作业辅导、学习计划、考试咨询、课程推荐**五大核心场景，打通「记忆入口读 → 三路融合意图识别 → Milvus 混合检索分层 RAG → LangGraph 7 大专职 Agent 并行编排 & interrupt 人工审批 → ResponseComposer 融合 → 记忆出口写 → 监控与 LLM-as-Judge 评测」完整工程闭环。

## 核心架构与技术亮点

1. **三路融合意图识别与结构化参数提取** (`core/intent_recognizer.py`)
   - **LLM Few-shot（70%）+ Embedding 向量相似度（20%）+ 规则关键词（10%）** 三路并行融合，支持细粒度教育意图修正（共覆盖 20+ 教育意图类别）。
   - 内置规则引擎零延迟提取 `subject`（学科）、`grade_level`（学段）、`exam_type`（目标考试）、`topic`（知识点）、`timeframe`（周期）、`difficulty`（基础水平）等结构化参数。

2. **Milvus 2.5+ 强 Schema 分层混合检索知识库与独立 Embedding 服务** (`core/embedding.py`, `mcp/knowledge_base.py`, `mcp/tool_manager.py`)
   - **单表强 Schema + Partition Key 治理**：将 4 大教育知识层（`textbook` / `homework_bank` / `exam_guide` / `course_catalog`）统一在 `zhilu_knowledge_base` Collection 中，以 `layer` 作为 Partition Key 实现高效分区过滤与一键跨层兜底。
   - **独立中文 Embedding 服务**：解耦向量计算与存储，通过 `EmbeddingService` 对接 OpenAI 兼容中文强模型（如 `BAAI/bge-m3`, 1024 维），离线或无密钥时自动降级为确定性 L2 归一化向量。
   - **Query Rewrite（教育口语化查询改写）**：将学生口语提问扩写为规范学科术语多角度子查询，显著提升召回率。

3. **意图门控 RAG、Milvus 原生多路混合召回、LLM 重排与工具高可用治理** (`api/main.py`, `mcp/tool_manager.py`)
   - **意图门控 RAG**：纯寒暄、致谢、人工转接跳过无效知识检索；教育类意图自动映射到对应优先知识层。
   - **Dense (HNSW/COSINE) + Sparse (BM25) + 原生 RRF 融合 + LLM 重排**：利用 Milvus 2.5+ 内置中文分词器与 BM25 Function 自动生成稀疏向量，与 `bge-m3` 稠密向量通过原生 `RRFRanker(k=60)` 融合后再由 LLM Rerank 精排。
   - **高可用治理**：三态熔断器（`CLOSED / OPEN / HALF_OPEN`）、超时控制（`timeout_s`）、TTL 缓存与可控 Fallback 降级。

4. **LangGraph 多 Agent 状态图编排、7 大专职 Agent 并行协同 & Reflexion 反思闭环** (`agents/agent_orchestrator.py`, `agents/graph/`, `agents/tools.py`, `core/langchain_llm.py`, `memory/reflection_memory.py`)
   - **局部替换、复用核心 Service**：编排层升级为 LangGraph 有环 `StateGraph`（`input_guard → memory_read → intent → (correction_diagnose | clarification | rag → router → [human_approval(interrupt)] → task_decompose → reflection_recall → Wave 1 专职 Agent Send 并行扇出 → wave_gate → [Wave 2 依赖接力] → composer → quality_gate → [reflect 回流重试] → memory_write)`），完整复用意图识别、Milvus 分层 RAG、三层记忆、Monitor 性能降权与 LLM-as-Judge 评测能力。
   - **按需复合任务拆解与 DAG 两波调度（`core/task_decomposer.py`）**：单意图请求 0ms 跳过；复合多领域请求由轻量 LLM 拆分为语义自包含、职责不越界的专属 `sub_query`（长文本支持只读附件挂载不抄原文），经 Kahn 环检测校验后按依赖波次执行——无依赖子任务 Wave 1 并发 `Send()`，存在前置依赖（如“先诊错 → 再按错因排计划”）时由 `wave_gate` 将 Wave 1 结论注入 Wave 2 接力执行，最后统一交 `composer` 融合。
   - **入口安全守卫与防注入隔离（`core/input_guard.py`）**：
     - 入口 `input_guard` 两级防线（0ms 确定性规则 + 可选灰色边界轻量 LLM 二分类）拦截 Prompt Injection / 越狱指令 / System Prompt 窃取 / 考场实时作弊；命中后直接短路至 `END`，跳过 Agent、工具与 `memory_write` 防止记忆污染；
     - 在 Agent 子图内使用 `<untrusted_reference_data>` 标签隔离 RAG 与历史记忆，防御间接提示词注入。
   - **Reflexion 反思与 Bad Case 闭环**：
     - 新增 `CORRECTION` 纠偏意图（`correction_diagnose` 节点自动记录 P0 Bad Case，区分歧义澄清与可行动重路由）；
     - `quality_gate` 两级漏斗偏差检查（第一级 0 Token 硬指标拦截合规/RAG低分/截断，第二级对灰色区间按需触发轻量二元 Checklist LLM 裁判）；
     - `reflect` 节点生成当场纠偏指令与跨轮泛化教训，严格限次（`max_retries=1`）回流重试；仅当重试验证通过后才将教训写入 Milvus 反思经验库（`zhilu_reflection_memory`，防自我污染），供后续会话通过 `reflection_recall` 自动召回避坑；
     - 提供 `POST /feedback`、`GET /bad-cases`、`POST /bad-cases/{case_id}/verify`、`GET /reflections` 完整闭环接口。
   - `GeneralAgent`：通用学习导诊与学情分流（`inspect_request_context`, `suggest_learning_fields`）
   - `KnowledgeQAAgent`：知识点答疑专家（`lookup_concept_card`, `build_concept_comparison`）
   - `HomeworkTutorAgent`：苏格拉底式作业辅导导师（`decompose_homework_problem`, `diagnose_student_mistake`）
   - `StudyPlanAgent`：个性化学习计划规划师（`generate_study_schedule`, `calculate_review_intervals`）
   - `ExamConsultAgent`：考试大纲与备考顾问（`query_exam_blueprint`, `estimate_prep_roadmap`）
   - `CourseRecommendAgent`：课程匹配与路径规划顾问（`match_courses`, `build_learning_path`）
   - `EscalationAgent`：人工教研/班主任非 LLM 确定性交接节点（`create_handoff_summary`），支持 LangGraph `interrupt()` 人工审批暂停与 `Command(resume=...)` 批准/驳回重定向恢复。
   - 每个专职 Agent 内置独立的 LangGraph `agent_model ⇄ ToolNode` 子图与严格白名单 JSON Schema 守卫；支持 `LANGGRAPH_LLM_PROVIDER=auto|anthropic|openai` 一键适配 DeepSeek Anthropic 兼容协议与 OpenAI `/v1` 协议，并附带最小验证脚本 `scripts/test_deepseek_langgraph.py`。

5. **三层学情记忆与冲突消解架构** (`memory/conversation_memory.py`)
   - **工作记忆与会话摘要（Redis）** + **情景记忆冲突消解管道（Milvus `zhilu_episodic_memory`，`user_id` Partition Key + HNSW/COSINE + `is_active`/`valid_to` 软失效）**：`_compress()` 一次 LLM 同时产出滚动摘要与原子事实，按每条事实检索 Top-3 活跃旧记忆，低相似度直通 `ADD`，高相似候选批量 1 次 LLM 裁决（`ADD / UPDATE / DELETE / NOOP`）并将冲突旧记录软失效保留成长轨迹。
   - **学生学情画像冲突清洗（Redis 持久化 KV + Pydantic `StudentProfile` 固定 Schema + 用户级并发锁）**：LLM 增量提炼 Patch，Python 代码层执行单值非空安全覆盖、列表归一化去重及 `weak_points ↔ mastered_topics` 双向互斥状态迁移清洗。

6. **动态 Skills 插件热加载与 120 条教育评测集闭环** (`core/skill_loader.py`, `skills/`, `evaluation/evaluator.py`)
   - 内置 6 大教育动态 Skills（`general_tutoring` / `knowledge_qa` / `homework_tutoring` / `study_planning` / `exam_consultation` / `course_recommendation`），支持 `POST /skills/reload` 零重启热更新。
   - **LLM-as-Judge 自动化评测**：内置 **120 条在线教育评测集**（100 条多元教育意图用例 + 20 条单/多轮辅导对话用例），输出意图准确率、Macro-F1、四维教学质量分与 5 分制综合评分，支持基线持久化与回归检测。

## 项目结构

```text
api/main.py                     FastAPI 入口、LangGraph 流式/恢复接口与 REST API
agents/agent_orchestrator.py    7 大教育专职 Agent、三层路由与 LangGraph 编排门面
agents/graph/                   LangGraph 状态定义、ToolNode 子图、核心节点与 StateGraph 拓扑构建器
agents/tools.py                 14 个教育领域专职工具 + 共享分层 RAG 工具
core/embedding.py               统一中文 Embedding 向量化服务（OpenAI 兼容 API + 离线归一化兜底）
core/input_guard.py             前置输入安全守卫（防 Prompt Injection/越狱/套提示词/考场作弊 + 间接注入隔离）
core/intent_recognizer.py       三路融合意图识别 + 教育结构化实体提取
core/task_decomposer.py         复合任务按需拆解器（规则门控 + 轻量 LLM sub_query 改写 + DAG 环检测与降级）
core/langchain_llm.py           LangChain ChatAnthropic / ChatOpenAI 协议适配工厂（适配 DeepSeek 双协议）
core/skill_loader.py            动态 Skills 插件热加载引擎
scripts/test_deepseek_langgraph.py DeepSeek + LangGraph bind_tools & 流式兼容最小验证 Demo
mcp/knowledge_base.py           Milvus 2.5+ 强 Schema 分层知识库 + Dense/BM25 原生混合检索 (RRF)
mcp/tool_manager.py             Query Rewrite、LLM Rerank、三态熔断器、超时与 Fallback
memory/task_state.py            跨轮结构化任务状态（Context Engineering L2：Pydantic 强 Schema + 防注入守卫 + 乐观锁状态机）
memory/conversation_memory.py   Redis + Milvus 三层记忆 + 跨轮 TaskState（工作记忆 / 原子事实冲突消解情景记忆 / Pydantic 强 Schema 学情画像）
memory/reflection_memory.py     Reflexion 跨会话反思经验库（Milvus Partition Key）与 Bad Case JSONL 采集池
monitor/performance_monitor.py  Prometheus 指标、Z-score 异常检测与路由动态降权
evaluation/evaluator.py         LLM-as-Judge 自动化评测与内置 120 条教育评测集
skills/                         6 大教育动态 Skills (SKILL.md)
frontend/                       React + Vite + Three.js 3D 神经拓扑控制台（全量覆盖 23 个后端接口：SSE 节点流/HITL 审批/Mermaid 拓扑/L2 任务状态/Bad Case 审核/反思库/基线晋升/Prometheus 指标）
.github/workflows/ci-cd.yml     GitHub Actions CI/CD 流水线（Ruff + Pytest + 前端 pnpm 构建 + Docker Buildx 推送 GHCR）
tests/                          自动化单元测试套件
```

## 快速启动

### 1. 配置环境变量

```bash
cp .env.example .env
# 在 .env 中填写 ANTHROPIC_API_KEY（及可选 ANTHROPIC_BASE_URL / ANTHROPIC_MODEL）
```

### 2. Docker Compose 一键启动（推荐）

```bash
docker compose up -d --build
```

### 3. 本地开发运行

```bash
# 后端 API
pip install -r requirements.txt
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# 前端 3D 控制台
cd frontend
pnpm install
pnpm dev
```

### 4. 运行单元测试

```bash
pip install -r requirements-dev.txt
python -m pytest -v
```

### 5. CI/CD 自动化流水线（GitHub Actions + GHCR）

仓库已内置 [.github/workflows/ci-cd.yml](.github/workflows/ci-cd.yml)，在推送至 `main` / `integrate_langgraph_orchestration`、打 `v*` Tag 或提交 PR 时自动触发：
1. **Backend CI**：`astral-sh/ruff-action`（高危错误 `E9/F63/F7/F82` 阻断 + 全量 lint 非阻断报告）+ `astral-sh/setup-uv` + 全量 `pytest -v tests/`；
2. **Frontend CI**：`pnpm/action-setup` + `actions/setup-node` + `pnpm install --frozen-lockfile` + `pnpm run build`（`tsc -b && vite build`）；
3. **Docker CD（GHCR）**：仅在前两项 CI 全绿后执行；PR 仅做 `Dockerfile` 生产镜像构建校验，Push / Tag 自动推送镜像至 `ghcr.io/gemx-xxx/tech-agent`（使用仓库内置 `GITHUB_TOKEN`，零额外密钥）。

## 核心接口

| 接口 | 说明 |
|---|---|
| `POST /chat` | 教育辅导主对话接口（LangGraph 全链路：记忆读 → 意图 → 分层 RAG → 多 Agent 并行 → 融合 → 记忆写） |
| `POST /chat/resume` | 恢复被 LangGraph `human_approval(interrupt)` 暂停的人工升级审批检查点 |
| `POST /chat/stream` | SSE 流式输出 LangGraph 各节点执行进度与最终辅导回复 |
| `GET /graph/mermaid` | 导出当前编译态 LangGraph 状态图的节点清单与 Mermaid 拓扑图 |
| `GET /task-state/{conv_id}` / `DELETE /task-state/{conv_id}` | 确定性直读或重置会话级跨轮结构化任务状态（Context Engineering L2：目标/硬约束/步骤进度/关键产物） |
| `POST /feedback` | 提交用户显式点踩/纠偏反馈，自动记录 P0 Bad Case 并支持在线纠正意图模板 |
| `GET /bad-cases` / `POST /bad-cases/{id}/verify` | 查看 Bad Case 草稿/统计，教研审核确认后一键晋升教训至 Reflexion 经验库 |
| `GET /reflections` | 查看 Milvus 跨会话 Reflexion 反思经验库中的已验证避坑教训 |
| `POST /search` | 查询改写 + 分层多路混合召回 + LLM 重排检索接口（支持 `layer` / `subject`） |
| `POST /knowledge/add` | 批量导入分层教育文档（`textbook` / `homework_bank` / `exam_guide` / `course_catalog`） |
| `GET /knowledge/stats` | 查看各知识层文档片段统计 |
| `GET /skills` / `POST /skills/reload` | 查看或热加载 6 大教育动态 Skills |
| `GET /monitor` / `GET /metrics` | 实时监控、路由降权状态与 Prometheus 指标 |
| `GET /trace/tools` | 查看最近多 Agent 与工具调用轨迹 |
| `POST /eval/run` / `POST /eval/baseline/promote` | 运行内置 120 条教育评测集（支持 `sample_size` 抽样与 `promote_baseline` 防回归覆写策略），支持历史归档与人工确认晋升黄金基线 |
