"""
评测基线防污染保护与历史时间戳归档专项单元测试：
  1. 首次达标自动写入 baseline.json 并归档至 history/eval_*.json；
  2. 检测出退化 (>5%) 或未达标时绝不覆写旧 baseline.json，同时仍归档本次退化报告；
  3. 连续两次退化运行时，始终与权威黄金基线对比，避免“退化相互掩盖”；
  4. 无退化且达标时自动晋升新基线；支持 promote_baseline=False 仅试跑及人工显式晋升。
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List

from evaluation.evaluator import EndToEndEvaluator, IntentTestCase, QualityScores


class _StubOrchestrator:
    async def run(self, req):
        return type(
            "Res",
            (),
            {
                "response": f"针对「{req.message}」的规范教学回答与分步引导。",
                "agent_type": type("AT", (), {"value": "knowledge_qa"})(),
                "intent": None,
            },
        )()


class _StubRecognizer:
    def __init__(self, mapping: Dict[str, str]):
        self.mapping = mapping

    async def recognize(self, message: str, history=None):
        pred = self.mapping.get(message, "other")
        return type(
            "IR",
            (),
            {
                "intent": type("I", (), {"value": pred})(),
                "confidence": 0.95,
                "reasoning": "stub",
            },
        )()


class _ScriptedJudge:
    def __init__(self, score: float):
        self.score = score

    async def judge(self, question: str, response: str, context=None) -> QualityScores:
        return QualityScores(
            relevance=self.score,
            accuracy=self.score,
            completeness=self.score,
            helpfulness=self.score,
        )


def test_eval_baseline_not_overwritten_on_regression_and_archives_history(tmp_path: Path):
    baseline_file = tmp_path / "baseline.json"
    cases = [
        IntentTestCase("什么是导数的几何意义？", "concept_explain"),
        IntentTestCase("帮我做个两周复习计划", "study_plan"),
    ]
    dialog = [{"question": "讲一下导数的几何意义"}]

    recognizer = _StubRecognizer({
        "什么是导数的几何意义？": "concept_explain",
        "帮我做个两周复习计划": "study_plan",
    })
    evaluator = EndToEndEvaluator(
        orchestrator=_StubOrchestrator(),
        recognizer=recognizer,
        api_key="dummy",
        baseline_path=str(baseline_file),
    )

    async def _run():
        # 1) 首次运行达标（0.90）：建立黄金基线，并归档到 history/
        evaluator._judge = _ScriptedJudge(0.90)
        r1 = await evaluator.run(intent_cases=cases, dialog_cases=dialog)
        assert r1.pass_rate == 1.0
        assert r1.regressions == []
        assert r1.baseline_updated is True
        assert baseline_file.exists()
        assert r1.history_file and Path(r1.history_file).exists()
        saved1 = json.loads(baseline_file.read_text(encoding="utf-8"))
        assert saved1["avg_scores"]["accuracy"] == 0.90

        # 2) 第二次运行发生严重退化（0.60，跌幅 33.3% > 5%）：报警且绝不覆盖旧 baseline.json！
        evaluator._judge = _ScriptedJudge(0.60)
        r2 = await evaluator.run(intent_cases=cases, dialog_cases=dialog)
        assert len(r2.regressions) >= 4
        assert r2.baseline_updated is False
        assert r2.history_file and Path(r2.history_file).exists()
        saved_after_r2 = json.loads(baseline_file.read_text(encoding="utf-8"))
        assert saved_after_r2["avg_scores"]["accuracy"] == 0.90

        # 3) 第三次连续退化（依然 0.60）：必须继续对照黄金基线 0.90 报警，绝不能因为和 r2 相同而漏报！
        r3 = await evaluator.run(intent_cases=cases, dialog_cases=dialog)
        assert len(r3.regressions) >= 4
        assert r3.baseline_updated is False

        # 4) 第四次修复并超越基线（0.95）：无退化且达标，自动晋升新基线
        evaluator._judge = _ScriptedJudge(0.95)
        r4 = await evaluator.run(intent_cases=cases, dialog_cases=dialog)
        assert r4.regressions == []
        assert r4.baseline_updated is True
        saved_after_r4 = json.loads(baseline_file.read_text(encoding="utf-8"))
        assert saved_after_r4["avg_scores"]["accuracy"] == 0.95

        # 5) 历史归档目录应完整保存全部 4 次评测报告
        history_files = list((tmp_path / "history").glob("eval_*.json"))
        assert len(history_files) == 4

    asyncio.run(_run())


def test_eval_baseline_dry_run_and_manual_promote(tmp_path: Path):
    baseline_file = tmp_path / "baseline.json"
    dialog = [{"question": "解释动态规划状态转移方程"}]
    evaluator = EndToEndEvaluator(
        orchestrator=_StubOrchestrator(),
        recognizer=_StubRecognizer({}),
        api_key="dummy",
        baseline_path=str(baseline_file),
    )

    async def _run():
        # 仅试跑（promote_baseline=False）：即使 0.92 达标也不写入 baseline.json
        evaluator._judge = _ScriptedJudge(0.92)
        r_dry = await evaluator.run(dialog_cases=dialog, promote_baseline=False)
        assert r_dry.baseline_updated is False
        assert not baseline_file.exists()

        # 人工显式确认晋升最近一次评测为新基线
        promoted = evaluator.promote_latest_as_baseline()
        assert promoted is not None
        assert promoted.baseline_updated is True
        assert baseline_file.exists()
        saved = json.loads(baseline_file.read_text(encoding="utf-8"))
        assert saved["avg_scores"]["accuracy"] == 0.92

    asyncio.run(_run())
