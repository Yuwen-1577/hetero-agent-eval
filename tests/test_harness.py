from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_eval import DraftCache
from src.evaluator import run_unit_test
from src.llm_client import LLMClient, LLMResponse, ModelConfig, compute_call_cost_usd, summarize_usage
from src.pipelines import (
    extract_python_code,
    run_hetero_gated,
    run_hetero_judge,
    run_multi_small_vote,
    run_single_frontier,
    run_single_small,
)


class _StubClient(LLMClient):
    """可控确定性测试桩，用于验证路由分支、投票平局、剪枝与早退逻辑。"""

    def __init__(
        self,
        name: str,
        role: str,
        reply: str,
        prompt_tokens: int = 100,
        completion_tokens: int = 50,
    ) -> None:
        cfg = ModelConfig(
            name=name,
            model=name,
            role=role,
            base_url="http://stub",
            api_key="stub",
            input_price_per_1m=0.08 if role == "small" else 2.50,
            output_price_per_1m=0.16 if role == "small" else 10.00,
        )
        super().__init__(cfg, mock=True)
        self._reply = reply
        self._pt = prompt_tokens
        self._ct = completion_tokens
        self.calls: list[tuple[str, list[dict[str, str]]]] = []

    def chat(self, messages: list[dict[str, str]], *, stage: str = "generate") -> LLMResponse:
        self.calls.append((stage, messages))
        return LLMResponse(
            content=self._reply,
            prompt_tokens=self._pt,
            completion_tokens=self._ct,
            total_tokens=self._pt + self._ct,
            model_name=self.config.name,
            role=self.config.role,
            cost_usd=compute_call_cost_usd(self._pt, self._ct, self.config),
        )


class EvaluatorTests(unittest.TestCase):
    def test_pass_and_assertion_error(self) -> None:
        code = "def add(a: int, b: int) -> int:\n    return a + b\n"
        ok = run_unit_test(code, "assert add(2, 3) == 5\n", timeout_sec=3.0)
        self.assertTrue(ok.passed)
        self.assertEqual(ok.pass_at_1, 1.0)
        self.assertIsNone(ok.error_type)

        bad = run_unit_test(code, "assert add(2, 3) == 6\n", timeout_sec=3.0)
        self.assertFalse(bad.passed)
        self.assertEqual(bad.error_type, "AssertionError")

    def test_timeout_isolation(self) -> None:
        infinite = "def hang() -> None:\n    while True:\n        pass\n"
        res = run_unit_test(infinite, "hang()\n", timeout_sec=0.4)
        self.assertFalse(res.passed)
        self.assertEqual(res.error_type, "TimeoutError")

    def test_setup_code_injection(self) -> None:
        setup = "def helper(x: int) -> int:\n    return x * 2\n"
        cand = "def solve(x: int) -> int:\n    return helper(x) + 1\n"
        res = run_unit_test(cand, "assert solve(4) == 9\n", timeout_sec=3.0, setup_code=setup)
        self.assertTrue(res.passed)

    def test_solution_class_and_float_tolerance(self) -> None:
        code = (
            "class Solution:\n"
            "    def half(self, x: int) -> float:\n"
            "        return x / 2.0 + 1e-7\n"
        )
        test = (
            "_fn = getattr(Solution(), 'half')\n"
            "assert math.isclose(_fn(3), 1.5, rel_tol=1e-5, abs_tol=1e-5)\n"
        )
        res = run_unit_test(code, test, timeout_sec=3.0)
        self.assertTrue(res.passed)


class PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.task = {
            "task_id": "unit/0",
            "entry_point": "double",
            "prompt": "def double(x: int) -> int:\n    '''Return 2*x'''\n",
            "public_tests": "assert double(2) == 4\n",
            "test_code": "assert double(2) == 4\nassert double(-3) == -6\n",
        }

    def test_extract_python_code_prefers_entry_point(self) -> None:
        raw = (
            "思路示例：\n```python\nx = 1\n```\n最终代码：\n"
            "```python\ndef double(x: int) -> int:\n    return x * 2\n```"
        )
        code = extract_python_code(raw, "double")
        self.assertIn("def double", code)
        self.assertNotIn("x = 1", code)

    def test_hetero_gated_fast_exit_skips_frontier(self) -> None:
        good = "```python\ndef double(x: int) -> int:\n    return x * 2\n```"
        smalls = [_StubClient(f"s{i}", "small", good) for i in range(3)]
        frontier = _StubClient("frontier", "frontier", "DECISION: SELECT 0")

        out = run_hetero_gated(
            self.task,
            smalls,
            frontier,
            fast_exit_on_all_pass=True,
        )
        self.assertEqual(out.trace["judge_decision_type"], "FAST_ACCEPT")
        self.assertEqual(out.usage["frontier_total_tokens"], 0)
        self.assertEqual(len(frontier.calls), 0)

    def test_hetero_gated_prunes_failed_and_duplicate_candidates(self) -> None:
        bad = "```python\ndef double(x: int) -> int:\n    return x + 1\n```"
        good = "```python\ndef double(x: int) -> int:\n    return x * 2\n```"
        smalls = [
            _StubClient("s0", "small", bad),
            _StubClient("s1", "small", good),
            _StubClient("s2", "small", good),
        ]
        frontier = _StubClient("frontier", "frontier", "DECISION: SELECT 1")

        out = run_hetero_gated(self.task, smalls, frontier, fast_exit_on_all_pass=False)
        self.assertEqual(out.trace["judge_decision"], "SELECT 1")
        # 1 个失败被剪枝 + 2 个相同成功草稿去重 -> 仅送 1 份进前沿裁判
        self.assertEqual(out.trace["num_sent_to_judge"], 1)
        self.assertEqual(len(frontier.calls), 1)

    def test_hetero_gated_zero_pass_escalates_directly(self) -> None:
        bad = "```python\ndef double(x: int) -> int:\n    return x + 1\n```"
        good = "```python\ndef double(x: int) -> int:\n    return x * 2\n```"
        smalls = [_StubClient(f"s{i}", "small", bad) for i in range(3)]
        frontier = _StubClient("frontier", "frontier", good)

        out = run_hetero_gated(self.task, smalls, frontier, fast_exit_on_all_pass=True)
        self.assertEqual(out.trace["judge_decision_type"], "ESCALATE_DIRECT")
        self.assertEqual(out.trace["num_sent_to_judge"], 0)
        self.assertEqual(frontier.calls[0][0], "generate")
        self.assertTrue(run_unit_test(out.final_code, self.task["test_code"]).passed)

    def test_single_and_vote_and_cache_roundtrip(self) -> None:
        good = "```python\ndef double(x: int) -> int:\n    return x * 2\n```"
        smalls = [_StubClient(f"s{i}", "small", good) for i in range(3)]
        frontier = _StubClient("frontier", "frontier", good)

        s_out = run_single_small(self.task, smalls)
        f_out = run_single_frontier(self.task, frontier)
        self.assertGreater(f_out.usage["frontier_cost_usd"], s_out.usage["small_cost_usd"])

        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "cache.jsonl"
            cache = DraftCache(cache_path, ["s0", "s1", "s2"])
            resp = LLMResponse(good, 50, 20, 70, "s0", "small", 0.000007)
            cache.put("unit/0", [good, good, good], [resp, resp, resp])

            reloaded = DraftCache(cache_path, ["s0", "s1", "s2"])
            got = reloaded.get("unit/0")
            self.assertIsNotNone(got)
            assert got is not None
            self.assertEqual(len(got[0]), 3)
            self.assertEqual(got[1][0].cost_usd, 0.000007)

            v_out = run_multi_small_vote(self.task, smalls, cached_drafts=got)
            self.assertTrue(v_out.trace["from_cache"])
            j_out = run_hetero_judge(self.task, smalls, frontier, cached_drafts=got)
            self.assertTrue(j_out.trace["from_cache"])
            self.assertEqual(j_out.trace["num_sent_to_judge"], 3)


class CostSummaryTests(unittest.TestCase):
    def test_summarize_usage_cost_and_ratio(self) -> None:
        r_small = LLMResponse("a", 1000, 500, 1500, "s0", "small", 0.00016)
        r_front = LLMResponse("b", 1000, 500, 1500, "f0", "frontier", 0.00750)
        summary = summarize_usage([r_small, r_front])
        self.assertEqual(summary["frontier_token_ratio"], 0.5)
        self.assertAlmostEqual(summary["total_cost_usd"], 0.00766, places=6)


if __name__ == "__main__":
    unittest.main()
