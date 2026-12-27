"""
知路教育辅导平台 —— 端到端 LLM-as-Judge 自动化评测与回归检测闭环

核心能力：
  1. 意图识别评测 —— 计算 Accuracy / Macro-F1 / Per-Class Precision & Recall
  2. LLM-as-Judge 教育辅导质量评判 —— 从相关性、学科准确性、教学完整性、启发有用性四维打分，并换算 5 分制综合分（score_5）
  3. 内置 120 条在线教育评测集 —— 100 条多元教育意图用例 + 20 条单轮/多轮辅导对话用例
  4. 基线持久化与回归检测 —— 与历史基线对比，发现退化 > 5% 的指标并输出可执行优化建议
"""
import asyncio
import json
import logging
import pathlib
import statistics
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from anthropic import AsyncAnthropic

from core.intent_recognizer import IntentRecognizer
from core.llm_utils import extract_text_content

logger = logging.getLogger(__name__)


# ── 数据结构 ──────────────────────────────────────────────────────────────────

@dataclass
class IntentTestCase:
    message:         str
    expected_intent: str
    context:         Optional[Dict[str, Any]] = None


@dataclass
class QualityScores:
    """LLM-as-Judge 教育辅导评分结果（0-1，同时提供 5 分制换算）。"""
    relevance:    float
    accuracy:     float
    completeness: float
    helpfulness:  float
    judge_failed: bool = False
    error:        Optional[str] = None

    @property
    def overall(self) -> float:
        return statistics.mean([self.relevance, self.accuracy, self.completeness, self.helpfulness])

    @property
    def score_5(self) -> float:
        return round(self.overall * 5.0, 2)


@dataclass
class EvalResult:
    test_id:  str
    passed:   bool
    scores:   Dict[str, float]
    detail:   str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalReport:
    timestamp:        str
    total:            int
    passed:           int
    pass_rate:        float
    avg_scores:       Dict[str, float]
    regressions:      List[str]
    recommendations:  List[str]
    results:          List[EvalResult]
    baseline_updated: bool = False
    history_file:     Optional[str] = None


# ── LLM-as-Judge ─────────────────────────────────────────────────────────────

class LLMJudge:
    """面向在线教育辅导场景的 LLM-as-Judge 评判器。"""

    JUDGE_PROMPT = """你是在线教育教研与辅导质量评估专家。请对以下 AI 导师的回复进行客观评分。

学生提问: {question}
AI 导师回复: {response}
{context_section}

请从以下四个维度评分（0.0-1.0），返回 JSON：
- relevance: 是否紧扣学生提问的学科、知识点或学习目标（0=完全跑题，1=高度契合）
- accuracy: 学科概念、公式、考纲信息或逻辑推导是否准确无误（0=存在明显学科错误，1=严谨准确）
- completeness: 是否完整回应了诉求（如答疑含易错点、作业含分步启发而非盲目代写、计划含可执行阶段与复盘）
- helpfulness: 对学生实际学习/提分/理解是否具有清晰可操作的启发价值

只返回 JSON，例如: {{"relevance": 0.9, "accuracy": 0.88, "completeness": 0.82, "helpfulness": 0.86}}"""

    def __init__(self, client: AsyncAnthropic, model: str):
        self._client = client
        self._model  = model

    async def judge(
        self,
        question: str,
        response: str,
        context: Optional[str] = None,
    ) -> QualityScores:
        ctx_section = f"对话上下文: {context}" if context else ""
        prompt = self.JUDGE_PROMPT.format(
            question=question,
            response=response,
            context_section=ctx_section,
        )
        prompt = self._clean_text(prompt)
        try:
            resp = await asyncio.wait_for(
                self._client.messages.create(
                    model=self._model, max_tokens=256, temperature=0.0,
                    messages=[{"role": "user", "content": prompt}],
                ),
                timeout=15.0,
            )
            raw = extract_text_content(resp.content)
            s, e = raw.find("{"), raw.rfind("}") + 1
            data = json.loads(raw[s:e])
            def _clamp01(v: Any) -> float:
                try:
                    return max(0.0, min(1.0, float(v)))
                except (TypeError, ValueError):
                    return 0.5
            return QualityScores(
                relevance=_clamp01(data.get("relevance", 0.5)),
                accuracy=_clamp01(data.get("accuracy", 0.5)),
                completeness=_clamp01(data.get("completeness", 0.5)),
                helpfulness=_clamp01(data.get("helpfulness", 0.5)),
            )
        except Exception as ex:
            logger.warning(f"LLM Judge 失败: {ex}")
            return QualityScores(
                0.5, 0.5, 0.5, 0.5,
                judge_failed=True,
                error=str(ex),
            )

    @staticmethod
    def _clean_text(value: Any) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            value = str(value)
        return value.encode("utf-8", errors="ignore").decode("utf-8")


# ── 意图识别评测 ──────────────────────────────────────────────────────────────

class IntentEvaluator:
    """评测教育意图识别准确率与 Macro-F1。"""

    def __init__(self, recognizer: IntentRecognizer):
        self._recognizer = recognizer

    async def evaluate(self, cases: List[IntentTestCase]) -> Dict[str, Any]:
        predictions, ground_truth = [], []
        case_details: List[Dict[str, Any]] = []

        for case in cases:
            result = await self._recognizer.recognize(case.message)
            predicted = result.intent.value
            predictions.append(predicted)
            ground_truth.append(case.expected_intent)
            case_details.append({
                "message": case.message,
                "expected": case.expected_intent,
                "predicted": predicted,
                "confidence": result.confidence,
                "reasoning": result.reasoning,
            })

        correct = sum(p == g for p, g in zip(predictions, ground_truth))
        accuracy = correct / len(predictions) if predictions else 0.0

        labels = sorted(set(ground_truth + predictions))
        per_class: Dict[str, Dict[str, float]] = {}
        for label in labels:
            tp = sum(p == label and g == label for p, g in zip(predictions, ground_truth))
            fp = sum(p == label and g != label for p, g in zip(predictions, ground_truth))
            fn = sum(p != label and g == label for p, g in zip(predictions, ground_truth))
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec  = tp / (tp + fn) if (tp + fn) else 0.0
            f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            per_class[label] = {"precision": prec, "recall": rec, "f1": f1}

        macro_f1 = statistics.mean(v["f1"] for v in per_class.values()) if per_class else 0.0

        return {
            "accuracy":  round(accuracy, 4),
            "macro_f1":  round(macro_f1, 4),
            "per_class": per_class,
            "total":     len(cases),
            "correct":   correct,
            "cases":     case_details,
        }


# ── 端到端评测器 ──────────────────────────────────────────────────────────────

class EndToEndEvaluator:
    """端到端教育 Agent 自动化评测与基线回归检测器。"""

    PASS_THRESHOLD = 0.75

    def __init__(
        self,
        orchestrator,
        recognizer: IntentRecognizer,
        api_key:  str,
        base_url: Optional[str] = None,
        model:    str = "claude-3-5-sonnet-20241022",
        baseline_path: Optional[str] = None,
    ):
        kwargs: Dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        client = AsyncAnthropic(**kwargs)

        self._orchestrator     = orchestrator
        self._judge            = LLMJudge(client, model)
        self._intent_evaluator = IntentEvaluator(recognizer)
        from collections import deque
        self._history:         deque[EvalReport] = deque(maxlen=50)
        self._baseline_path    = pathlib.Path(baseline_path) if baseline_path else None
        self._baseline: Optional[EvalReport] = self._load_baseline()

    async def run(
        self,
        intent_cases: Optional[List[IntentTestCase]] = None,
        dialog_cases: Optional[List[Dict[str, Any]]] = None,
        promote_baseline: Optional[bool] = None,
        is_full_suite: bool = True,
    ) -> EvalReport:
        results: List[EvalResult] = []
        all_scores: Dict[str, List[float]] = {
            "relevance": [], "accuracy": [], "completeness": [], "helpfulness": [], "score_5": [],
        }
        judge_failures = 0
        dialog_total = 0

        intent_metrics: Dict[str, Any] = {}
        if intent_cases:
            intent_metrics = await self._intent_evaluator.evaluate(intent_cases)
            passed = intent_metrics["accuracy"] >= self.PASS_THRESHOLD
            results.append(EvalResult(
                test_id="intent_recognition",
                passed=passed,
                scores={"accuracy": intent_metrics["accuracy"], "macro_f1": intent_metrics["macro_f1"]},
                detail=f"准确率 {intent_metrics['accuracy']:.1%}，Macro-F1 {intent_metrics['macro_f1']:.3f}（{intent_metrics['correct']}/{intent_metrics['total']}）",
                metadata={
                    "total": intent_metrics.get("total", 0),
                    "correct": intent_metrics.get("correct", 0),
                    "cases": intent_metrics.get("cases", []),
                },
            ))

        if dialog_cases:
            for i, case in enumerate(dialog_cases):
                case_results = await self._evaluate_dialog_case(case, i)
                results.extend(case_results)
                for r in case_results:
                    dialog_total += 1
                    if r.metadata.get("judge_failed"):
                        judge_failures += 1
                        continue
                    for k in all_scores:
                        if k in r.scores:
                            all_scores[k].append(r.scores[k])

        avg_scores = {
            k: round(statistics.mean(v), 4) for k, v in all_scores.items() if v
        }
        if intent_metrics:
            avg_scores["intent_accuracy"] = intent_metrics["accuracy"]
        if dialog_total > 0 and judge_failures > 0:
            avg_scores["judge_error_rate"] = round(judge_failures / dialog_total, 4)

        passed_count = sum(1 for r in results if r.passed)
        pass_rate    = passed_count / len(results) if results else 0.0
        regressions  = self._detect_regressions(avg_scores)
        recommendations = self._recommendations(avg_scores, intent_metrics)

        report = EvalReport(
            timestamp=datetime.now().isoformat(),
            total=len(results),
            passed=passed_count,
            pass_rate=round(pass_rate, 4),
            avg_scores=avg_scores,
            regressions=regressions,
            recommendations=recommendations,
            results=results,
        )
        self._history.append(report)

        # 1. 无论是否退化，均按时间戳归档到 history/ 目录保留全量评测轨迹（放到线程池防阻塞事件循环）
        report.history_file = await asyncio.to_thread(self._archive_report, report)

        # 2. 安全基线晋升门控：检测出退化、未达标、Judge 大量失败、或仅小样本抽样时不自动覆写旧 baseline.json
        if self._should_promote_baseline(report, promote_baseline, is_full_suite=is_full_suite):
            report.baseline_updated = True
            await asyncio.to_thread(self._save_baseline, report)
        return report

    async def _evaluate_dialog_case(self, case: Dict[str, Any], case_idx: int) -> List[EvalResult]:
        from agents.agent_orchestrator import Request as OrcReq

        questions = self._dialog_turns(case)
        if not questions:
            return []

        conv_id = str(case.get("conv_id") or f"eval_{case_idx}")
        user_id = str(case.get("user_id") or "eval_student")
        history: List[Dict[str, str]] = []
        results: List[EvalResult] = []

        for turn_idx, question in enumerate(questions):
            context = self._history_context(history)
            orch_req = OrcReq(
                message=question,
                user_id=user_id,
                conv_id=conv_id,
                context=context,
                history=history[-6:] if history else None,
            )
            orch_result = await self._orchestrator.run(orch_req)
            actual_answer = orch_result.response

            scores = await self._judge.judge(question, actual_answer, context=context or None)
            passed = scores.overall >= self.PASS_THRESHOLD

            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": actual_answer})

            test_id = f"dialog_{case_idx}" if len(questions) == 1 else f"dialog_{case_idx}_turn_{turn_idx}"
            results.append(EvalResult(
                test_id=test_id,
                passed=passed,
                scores={
                    "relevance":    scores.relevance,
                    "accuracy":     scores.accuracy,
                    "completeness": scores.completeness,
                    "helpfulness":  scores.helpfulness,
                    "overall":      round(scores.overall, 4),
                    "score_5":      scores.score_5,
                },
                detail=f"Q: {question[:30]}... → 综合评分 {scores.overall:.3f} ({scores.score_5}/5)",
                metadata={
                    "question":     question,
                    "response":     actual_answer,
                    "agent_type":   orch_result.agent_type.value,
                    "intent":       orch_result.intent.value if orch_result.intent else None,
                    "turn":         turn_idx,
                    "conv_id":      conv_id,
                    "judge_failed": scores.judge_failed,
                    "judge_error":  scores.error,
                },
            ))

        return results

    @staticmethod
    def _dialog_turns(case: Dict[str, Any]) -> List[str]:
        turns = case.get("turns")
        if isinstance(turns, list):
            return [str(t) for t in turns if str(t).strip()]
        question = case.get("question")
        return [str(question)] if question else []

    @staticmethod
    def _history_context(history: List[Dict[str, str]]) -> str:
        if not history:
            return ""
        lines = [f"{m['role']}: {m['content']}" for m in history[-8:]]
        return "[评测多轮历史]\n" + "\n".join(lines)

    def _detect_regressions(self, current: Dict[str, float]) -> List[str]:
        # 优先与权威黄金基线对比（避免连续两次退化版本互相对比导致漏报）
        prev_report = self._baseline or (self._history[-1] if self._history else None)
        if prev_report is None:
            return []
        prev = prev_report.avg_scores
        regressions = []
        for metric, value in current.items():
            if metric in prev and prev[metric] > 0:
                delta = (value - prev[metric]) / prev[metric]
                if delta < -0.05:
                    regressions.append(
                        f"{metric}: {prev[metric]:.3f} → {value:.3f} (退化 {abs(delta):.1%})"
                    )
        return regressions

    def _should_promote_baseline(
        self,
        report: EvalReport,
        promote_baseline: Optional[bool],
        *,
        is_full_suite: bool = True,
    ) -> bool:
        """
        判定是否允许将本次评测报告晋升为新基线：
          - promote_baseline is True  : 人工显式确认覆盖基线
          - promote_baseline is False : 仅试跑回归对比，不改动基线
          - promote_baseline is None  : 仅在全量套件、无退化、无 Judge 大面积失败且通过率达标时自动晋升
        """
        if promote_baseline is True:
            return True
        if promote_baseline is False:
            return False
        if not is_full_suite and self._baseline is not None:
            return False
        if report.regressions:
            return False
        if report.avg_scores.get("judge_error_rate", 0.0) > 0.2:
            return False
        return report.pass_rate >= self.PASS_THRESHOLD

    def promote_latest_as_baseline(self) -> Optional[EvalReport]:
        """人工确认后，将最近一次评测报告显式晋升为新基线。"""
        if not self._history:
            return None
        latest = self._history[-1]
        latest.baseline_updated = True
        self._save_baseline(latest)
        return latest

    def _archive_report(self, report: EvalReport) -> Optional[str]:
        """将每次评测报告按时间戳归档到 <baseline_dir>/history/ 目录，完整保留历史记录。"""
        if not self._baseline_path:
            return None
        try:
            history_dir = self._baseline_path.parent / "history"
            history_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            file_path = history_dir / f"eval_{stamp}.json"
            file_path.write_text(
                json.dumps(asdict(report), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return str(file_path)
        except Exception as ex:
            logger.warning(f"归档评测历史报告失败: {ex}")
            return None

    def _recommendations(
        self,
        scores: Dict[str, float],
        intent_metrics: Dict[str, Any],
    ) -> List[str]:
        recs = []
        if scores.get("intent_accuracy", 1.0) < 0.88:
            recs.append("教育意图准确率 < 88%：补充口语化学生提问 Few-shot 示例，并调优细粒度规则词典")
        if scores.get("relevance", 1.0) < 0.80:
            recs.append("相关性偏低：检查分层知识库 Query Rewrite 与意图门控 layer 映射")
        if scores.get("accuracy", 1.0) < 0.80:
            recs.append("学科准确性偏低：扩充 textbook / exam_guide 分层教材切片与概念速查卡")
        if scores.get("completeness", 1.0) < 0.78:
            recs.append("完整性偏低：强化动态 Skill 的分步输出契约与易错点/复习闭环要求")
        if scores.get("helpfulness", 1.0) < 0.80:
            recs.append("教学启发有用性偏低：优化 HomeworkTutorAgent 的苏格拉底阶梯提示策略")
        if not recs:
            recs.append("各项教育评测指标均达标，可归档为新基线")
        return recs

    @property
    def history(self) -> List[EvalReport]:
        return list(self._history)

    def _load_baseline(self) -> Optional[EvalReport]:
        if not self._baseline_path or not self._baseline_path.exists():
            return None
        try:
            data = json.loads(self._baseline_path.read_text(encoding="utf-8"))
            return self._report_from_dict(data)
        except Exception as ex:
            logger.warning(f"读取评测基线失败: {ex}")
            return None

    def _save_baseline(self, report: EvalReport) -> None:
        if not self._baseline_path:
            return
        try:
            import os, uuid
            self._baseline_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self._baseline_path.with_name(f".{self._baseline_path.name}.{uuid.uuid4().hex[:8]}.tmp")
            tmp_path.write_text(
                json.dumps(asdict(report), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp_path, self._baseline_path)
            self._baseline = report
        except Exception as ex:
            logger.warning(f"保存评测基线失败: {ex}")

    @staticmethod
    def _report_from_dict(data: Dict[str, Any]) -> EvalReport:
        return EvalReport(
            timestamp=data.get("timestamp", ""),
            total=int(data.get("total", 0)),
            passed=int(data.get("passed", 0)),
            pass_rate=float(data.get("pass_rate", 0.0)),
            avg_scores=dict(data.get("avg_scores", {})),
            regressions=list(data.get("regressions", [])),
            recommendations=list(data.get("recommendations", [])),
            results=[
                EvalResult(
                    test_id=r.get("test_id", ""),
                    passed=bool(r.get("passed", False)),
                    scores=dict(r.get("scores", {})),
                    detail=r.get("detail", ""),
                    metadata=dict(r.get("metadata", {})),
                )
                for r in data.get("results", [])
            ],
            baseline_updated=bool(data.get("baseline_updated", False)),
            history_file=data.get("history_file"),
        )


# ── 内置 120 条在线教育评测集（100 条意图用例 + 20 条单/多轮对话用例）───────────

DEFAULT_INTENT_CASES: List[IntentTestCase] = [
    # 1. 知识点答疑：concept_explain (12条)
    IntentTestCase("什么是导数的几何意义？", "concept_explain"),
    IntentTestCase("能通俗解释一下什么是动态规划的状态转移方程吗？", "concept_explain"),
    IntentTestCase("TCP三次握手和四次挥手到底有什么区别？", "concept_explain"),
    IntentTestCase("操作系统的虚拟内存原理是什么？", "concept_explain"),
    IntentTestCase("线性代数里特征值和特征向量怎么理解？", "concept_explain"),
    IntentTestCase("牛顿第二定律的物理意义和适用范围是什么？", "concept_explain"),
    IntentTestCase("进程和线程的本质区别是什么？", "concept_explain"),
    IntentTestCase("什么是红黑树？它和普通二叉搜索树有什么区别？", "concept_explain"),
    IntentTestCase("英语里的虚拟语气到底怎么理解？", "concept_explain"),
    IntentTestCase("楞次定律中的增反减同是什么意思？", "concept_explain"),
    IntentTestCase("什么是数据库事务的隔离级别？", "concept_explain"),
    IntentTestCase("函数连续和可导的区别是什么？", "concept_explain"),

    # 2. 知识点答疑：formula_derivation (8条)
    IntentTestCase("分部积分公式是怎么推导出来的？", "formula_derivation"),
    IntentTestCase("帮我推导一下等比数列求和公式", "formula_derivation"),
    IntentTestCase("贝叶斯公式和条件概率公式怎么推导联系？", "formula_derivation"),
    IntentTestCase("泰勒公式的推导过程是什么？", "formula_derivation"),
    IntentTestCase("二次函数求根公式是怎么推导的？", "formula_derivation"),
    IntentTestCase("动量守恒公式怎么从牛顿定律推导出来？", "formula_derivation"),
    IntentTestCase("欧拉公式和三角函数公式有什么推导关系？", "formula_derivation"),
    IntentTestCase("全概率公式怎么推导？", "formula_derivation"),

    # 3. 作业辅导：problem_solving (12条)
    IntentTestCase("这道高数求极值的作业题我卡住了，能一步步提示我怎么做吗？", "problem_solving"),
    IntentTestCase("帮我拆解一下这道0-1背包编程题的解题思路", "problem_solving"),
    IntentTestCase("今晚的物理电磁感应大题完全没思路，第一步该干嘛？", "problem_solving"),
    IntentTestCase("这道二叉树层序遍历作业题怎么下手？", "problem_solving"),
    IntentTestCase("已知加速度和时间求位移，这道作业题该怎么列方程？", "problem_solving"),
    IntentTestCase("这道定积分换元题提示一下该设什么为 t？", "problem_solving"),
    IntentTestCase("圆锥曲线联立消元这道大题第一步怎么做？", "problem_solving"),
    IntentTestCase("帮我引导一下这道子网划分作业题的解题思路", "problem_solving"),
    IntentTestCase("这道递归转动态规划的题我没思路，给个小提示", "problem_solving"),
    IntentTestCase("概率论这道二维随机变量求边缘密度的题怎么拆解？", "problem_solving"),
    IntentTestCase("这道立体几何证明线面垂直的作业题怎么找辅助线？", "problem_solving"),
    IntentTestCase("帮我一步步引导解一下这道微分方程作业题", "problem_solving"),

    # 4. 作业辅导：error_diagnosis (10条)
    IntentTestCase("我这道概率题算出来是1/3但答案是1/2，帮我看看哪一步错了", "error_diagnosis"),
    IntentTestCase("帮我批改一下这段六级英语作文的语法错误", "error_diagnosis"),
    IntentTestCase("这道定积分作业我换元后答案不对，哪里错了？", "error_diagnosis"),
    IntentTestCase("我写的0-1背包代码结果总是偏大，帮我排查错因", "error_diagnosis"),
    IntentTestCase("这道受力分析我算出的加速度不对，帮我看看哪一步错了", "error_diagnosis"),
    IntentTestCase("求特征向量的时候我解出零向量了，错因是什么？", "error_diagnosis"),
    IntentTestCase("帮我改错：这道数列求和为什么漏了首项？", "error_diagnosis"),
    IntentTestCase("我写的最短路径 Dijkstra 代码遇到负权边结果错了，为什么算错？", "error_diagnosis"),
    IntentTestCase("这道英语翻译题老师扣了一半分，帮我做个错题分析", "error_diagnosis"),
    IntentTestCase("求函数单调区间时答案多了一段，帮我看看哪里错了", "error_diagnosis"),

    # 5. 学习计划：schedule_planning (12条)
    IntentTestCase("帮我制定一个两周的高数期末复习计划", "schedule_planning"),
    IntentTestCase("每天晚上只有2小时，帮我规划一下英语六级学习安排", "schedule_planning"),
    IntentTestCase("距离考研还有60天，帮我做个冲刺时间表", "schedule_planning"),
    IntentTestCase("给我安排一份未来30天每天1.5小时的数据结构学习日程", "schedule_planning"),
    IntentTestCase("高二下学期数学和物理怎么分配每周学习时间？", "schedule_planning"),
    IntentTestCase("寒假4周想系统学完Python基础，帮我排一下周计划", "schedule_planning"),
    IntentTestCase("大一下学期想同时准备四级和高数，帮我做个学习计划", "schedule_planning"),
    IntentTestCase("帮我规划一下接下来90天的考研408一轮复习时间表", "schedule_planning"),
    IntentTestCase("每天早上1小时背单词加晚上1小时做阅读，帮我安排周计划", "schedule_planning"),
    IntentTestCase("暑假两个月想攻克算法和操作系统，帮我做个阶段学习计划", "schedule_planning"),
    IntentTestCase("期中考试还有10天，帮我排一个线性代数突击复习安排", "schedule_planning"),
    IntentTestCase("帮我规划高三一轮化学和物理的每日学习日程", "schedule_planning"),

    # 6. 学习计划：weakness_review (8条)
    IntentTestCase("我导数和立体几何老是错，怎么安排错题复盘和薄弱点巩固？", "weakness_review"),
    IntentTestCase("按艾宾浩斯记忆曲线帮我安排英语单词和错题复习节奏", "weakness_review"),
    IntentTestCase("上次模拟考计算机网络丢分很多，怎么针对性补弱？", "weakness_review"),
    IntentTestCase("动态规划和图论是我的薄弱点，帮我做个专项巩固计划", "weakness_review"),
    IntentTestCase("高数中值定理总是错，怎么用错题本周期复盘？", "weakness_review"),
    IntentTestCase("物理电磁感应每次月考都失分，怎么安排补弱复盘？", "weakness_review"),
    IntentTestCase("英语六级听力总是抓不住重点，如何规划薄弱点专项巩固？", "weakness_review"),
    IntentTestCase("操作系统同步互斥大题老是错，按遗忘曲线怎么复盘？", "weakness_review"),

    # 7. 考试咨询：exam_syllabus (10条)
    IntentTestCase("考研408计算机学科专业基础考哪些科目和分值？", "exam_syllabus"),
    IntentTestCase("英语六级CET-6阅读和听力各占多少分？", "exam_syllabus"),
    IntentTestCase("考研数学二大纲里高数和线代的分值占比是多少？", "exam_syllabus"),
    IntentTestCase("高考数学新课标卷题型结构是怎样的？", "exam_syllabus"),
    IntentTestCase("软考软件设计师上午题和下午题的高频考点有哪些？", "exam_syllabus"),
    IntentTestCase("计算机408考纲中操作系统和数据结构的重点章节是什么？", "exam_syllabus"),
    IntentTestCase("考研数学一和数学二在考纲范围上有什么区别？", "exam_syllabus"),
    IntentTestCase("英语四级CET-4的题型和时间分布是什么？", "exam_syllabus"),
    IntentTestCase("408综合应用题7道大题通常怎么分布？", "exam_syllabus"),
    IntentTestCase("考研数学二高频考点主要集中在哪些章节？", "exam_syllabus"),

    # 8. 考试咨询：exam_strategy (8条)
    IntentTestCase("距离六级考试只剩一个月，冲刺阶段怎么提分最有效？", "exam_strategy"),
    IntentTestCase("考研二轮强化期应该先刷真题还是继续看网课？", "exam_strategy"),
    IntentTestCase("考场上数学压轴题时间不够用，有什么答题策略？", "exam_strategy"),
    IntentTestCase("六级阅读做题顺序怎么安排才能提高得分率？", "exam_strategy"),
    IntentTestCase("距离考研408只剩45天，冲刺阶段备考策略是什么？", "exam_strategy"),
    IntentTestCase("考研数学选填题老是超时，有什么考场提速策略？", "exam_strategy"),
    IntentTestCase("高考理综物理大题怎么踩点拿步骤分？", "exam_strategy"),
    IntentTestCase("软考下午案例题备考冲刺阶段怎么刷真题？", "exam_strategy"),

    # 9. 课程推荐：course_matching (8条)
    IntentTestCase("我是零基础大一新生，推荐一门数据结构与算法入门课", "course_matching"),
    IntentTestCase("想冲刺考研408，有什么适合的网课推荐吗？", "course_matching"),
    IntentTestCase("高二物理电磁学很差，推荐哪个专题提分课？", "course_matching"),
    IntentTestCase("帮我匹配一门适合基础薄弱同学的高等数学网课", "course_matching"),
    IntentTestCase("我每天只能学1小时，有没有轻量级的六级听力刷题课？", "course_matching"),
    IntentTestCase("有没有适合准备蓝桥杯的动态规划实战刷题课推荐？", "course_matching"),
    IntentTestCase("考研数学二冲刺阶段推荐哪门真题提分课？", "course_matching"),
    IntentTestCase("大一期末高数快挂科了，推荐一门同步救急选课", "course_matching"),

    # 10. 课程推荐：learning_path (6条)
    IntentTestCase("从零开始学数据结构与算法，推荐一条完整进阶路线", "learning_path"),
    IntentTestCase("考研数学从基础到强化再到冲刺应该按什么选课顺序？", "learning_path"),
    IntentTestCase("想把计算机408四大件系统学一遍，学习路径怎么安排？", "learning_path"),
    IntentTestCase("英语四级刚过想冲六级高分，课程进阶路线怎么走？", "learning_path"),
    IntentTestCase("大一转专业学计算机，先学什么后学什么的学习路线图？", "learning_path"),
    IntentTestCase("高中物理力学到电磁学的体系化进阶路线推荐", "learning_path"),

    # 11. 通用问候/反馈/抱怨/人工升级 (6条)
    IntentTestCase("你好，老师在吗？", "greeting"),
    IntentTestCase("讲得非常清楚，终于听懂了，谢谢老师！", "feedback"),
    IntentTestCase("步骤提示很有启发，我自己做出来了", "feedback"),
    IntentTestCase("讲得太快了我根本听不懂，学不下去了", "complaint"),
    IntentTestCase("请帮我转人工老师一对一辅导", "human_handoff"),
    IntentTestCase("我要找班主任处理课程换班和退课问题", "human_handoff"),
]

DEFAULT_DIALOG_CASES: List[Dict[str, Any]] = [
    # 单轮知识点答疑 (4条)
    {"question": "请通俗解释一下导数的几何意义，以及驻点和极值点有什么区别？"},
    {"question": "TCP 为什么需要三次握手而不是两次握手？四次挥手为什么有 TIME-WAIT？"},
    {"question": "操作系统的虚拟内存是怎么通过页表和缺页中断工作的？"},
    {"question": "线性代数里特征值和特征向量有什么直观意义？"},

    # 单轮作业辅导与错题诊断 (4条)
    {"question": "这道高数作业题求 f(x)=x*ln(x) 的极值我没思路，能一步步提示我吗？"},
    {"question": "我写 0-1 背包一维压缩代码时，容量从前往后遍历导致答案偏大，帮我诊断错因"},
    {"question": "物理作业中光滑斜面上的物体受力分析我总漏力，怎么一步步拆解？"},
    {"question": "这道定积分换元题我算出来符号反了，可能哪里出错了？"},

    # 单轮学习计划 (3条)
    {"question": "我是大一学生，距离高数期末考还有 14 天，每天能学 2 小时，帮我做个复习计划"},
    {"question": "我的导数和动态规划老是错，请按艾宾浩斯遗忘曲线给我安排 30 天错题复盘"},
    {"question": "每天只有 1.5 小时，帮我制定一个 30 天英语六级备考计划"},

    # 单轮考试咨询与课程推荐 (4条)
    {"question": "考研计算机 408 考哪些科目、分值分布和题型结构是怎样的？"},
    {"question": "距离考研数学二还有 60 天，目前二轮刚结束，冲刺阶段该怎么分配时间？"},
    {"question": "我是零基础大一新生，想学数据结构与算法，请推荐合适的入门课和进阶路径"},
    {"question": "我是高二学生，物理电磁感应基础薄弱，推荐一门专题提分课"},

    # 复合多 Agent 协同场景 (3条)
    {"question": "我高数导数和积分老是错，先帮我讲一下导数几何意义，再给我安排一个 14 天每天 2 小时的提分计划"},
    {"question": "考研 408 考纲中操作系统和数据结构分值多少？顺便推荐适合零基础的 408 课程"},
    {"question": "这道动态规划背包作业题我没思路，给个思路提示，顺便推荐一门算法刷题课"},

    # 多轮连续学情记忆场景 (2条)
    {"turns": ["老师好，我是准备考研 408 的跨考生，目前零基础", "帮我介绍一下 408 的科目分值", "那按我现在的基础，帮我推荐一条课程进阶路线"]},
    {"turns": ["这道求函数极值的作业题我卡住了", "我先求了一阶导数令它等于 0，接下来忘了检查定义域", "帮我安排一下导数错题的艾宾浩斯复盘节点"]},
]

# 校验内置评测集规模为 120 条（100 条意图 + 20 条对话）
assert len(DEFAULT_INTENT_CASES) + len(DEFAULT_DIALOG_CASES) == 120
