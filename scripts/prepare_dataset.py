from __future__ import annotations

import argparse
import ast
import base64
from collections import Counter
import gzip
import json
from pathlib import Path
import pickle
import random
import re
import sys
from typing import Any
import urllib.request
import zlib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluator import run_unit_test

HUMANEVAL_URL = (
    "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
)
LIVECODEBENCH_V6_URL = (
    "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/test6.jsonl"
)

_DOCTEST_CALL_RE = re.compile(r"^\s*>>>\s*(.+?)\s*$")
_INLINE_EXAMPLE_RE_TEMPLATE = (
    r"^\s*(?:>>>\s*)?({entry_point}\([^\n]*?\))\s*(?:=>|==|->|➞)\s*(.+?)\s*$"
)


def _http_get_bytes(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "hetero-agent-eval/0.2"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _extract_setup_code_from_prompt(prompt: str, entry_point: str) -> str:
    """保留 HumanEval prompt 中位于目标函数之前的辅助函数与导入（如 HumanEval/32, 38, 50）。"""
    lines = prompt.splitlines()
    target_re = re.compile(rf"^def\s+{re.escape(entry_point)}\s*\(")
    prefix_lines: list[str] = []
    for line in lines:
        if target_re.match(line):
            break
        prefix_lines.append(line)
    prefix = "\n".join(prefix_lines).strip()
    if not prefix:
        return ""
    try:
        ast.parse(prefix)
        return prefix
    except SyntaxError:
        return ""


def _build_assert_stmt(expr: str, expected_raw: str) -> str | None:
    cleaned = expected_raw.split("#", 1)[0].strip().rstrip(".,;")
    if not cleaned:
        return None
    try:
        expected_val = ast.literal_eval(cleaned)
    except (ValueError, SyntaxError):
        return None
    if isinstance(expected_val, float):
        stmt = (
            f"assert math.isclose(({expr}), {expected_val!r}, "
            f"rel_tol=1e-5, abs_tol=1e-5)"
        )
    else:
        stmt = f"assert ({expr}) == {expected_val!r}"
    try:
        ast.parse(stmt)
    except SyntaxError:
        return None
    return stmt


def _extract_humaneval_public_tests(
    prompt: str,
    entry_point: str,
    canonical_full_code: str,
    setup_code: str,
) -> str:
    """仅从题目 docstring 中的公开示例（>>> / == / => / -> / ➞）提取断言，并用标准解过滤不可执行的伪代码样例。"""
    lines = prompt.splitlines()
    inline_re = re.compile(_INLINE_EXAMPLE_RE_TEMPLATE.format(entry_point=re.escape(entry_point)))
    candidates: list[str] = []

    i = 0
    while i < len(lines):
        inline_match = inline_re.match(lines[i])
        if inline_match:
            stmt = _build_assert_stmt(inline_match.group(1).strip(), inline_match.group(2).strip())
            if stmt:
                candidates.append(stmt)
            i += 1
            continue

        match = _DOCTEST_CALL_RE.match(lines[i])
        if match:
            expr = match.group(1).strip()
            if entry_point in expr and i + 1 < len(lines):
                expected_line = lines[i + 1].strip()
                if (
                    expected_line
                    and not expected_line.startswith(">>>")
                    and not expected_line.startswith('"""')
                    and not expected_line.startswith("'''")
                    and not expected_line.startswith("...")
                ):
                    stmt = _build_assert_stmt(expr, expected_line)
                    if stmt:
                        candidates.append(stmt)
            i += 2
        else:
            i += 1

    # 去重保序并用官方标准解验证每条公开断言
    seen: set[str] = set()
    valid_assertions: list[str] = []
    for stmt in candidates:
        if stmt in seen:
            continue
        seen.add(stmt)
        res = run_unit_test(
            canonical_full_code,
            stmt,
            timeout_sec=3.0,
            setup_code=setup_code,
        )
        if res.passed:
            valid_assertions.append(stmt)

    # 即使无清晰示例断言，也确保入口函数存在（纯冒烟检查，不接触隐藏测试）
    if not valid_assertions:
        return f"assert callable({entry_point})\n"
    return "\n".join(valid_assertions) + "\n"


def fetch_humaneval(verify: bool = True) -> list[dict[str, Any]]:
    print(f"[1/2] Downloading HumanEval from {HUMANEVAL_URL} ...")
    raw = gzip.decompress(_http_get_bytes(HUMANEVAL_URL)).decode("utf-8")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]

    tasks: list[dict[str, Any]] = []
    verified_ok = 0
    public_with_asserts = 0

    for row in rows:
        task_id = row["task_id"]
        entry_point = row["entry_point"]
        prompt = row["prompt"]
        canonical_full = prompt + row["canonical_solution"]
        setup_code = _extract_setup_code_from_prompt(prompt, entry_point)

        # HumanEval 官方测试脚本通过 check(candidate) 验收
        test_code = f"{row['test'].rstrip()}\n\ncheck({entry_point})\n"
        public_tests = _extract_humaneval_public_tests(
            prompt=prompt,
            entry_point=entry_point,
            canonical_full_code=canonical_full,
            setup_code=setup_code,
        )
        if "==" in public_tests or "isclose" in public_tests:
            public_with_asserts += 1

        if verify:
            eval_res = run_unit_test(
                canonical_full,
                test_code,
                timeout_sec=5.0,
                setup_code=setup_code,
            )
            if not eval_res.passed:
                raise RuntimeError(
                    f"HumanEval canonical verification failed on {task_id}: "
                    f"{eval_res.error_type}: {eval_res.error_message}"
                )
            verified_ok += 1

        tasks.append(
            {
                "task_id": task_id,
                "source": "humaneval",
                "difficulty": "standard",
                "entry_point": entry_point,
                "prompt": prompt,
                "setup_code": setup_code,
                "public_tests": public_tests,
                "test_code": test_code,
                "metadata": {
                    "has_docstring_asserts": "==" in public_tests or "isclose" in public_tests,
                },
            }
        )

    print(
        f"  -> HumanEval ready: {len(tasks)} tasks "
        f"(canonical verified: {verified_ok}/{len(tasks)}, "
        f"with docstring public asserts: {public_with_asserts})"
    )
    return tasks


def _decode_lcb_private_cases(raw_private: str) -> list[dict[str, Any]]:
    try:
        return json.loads(raw_private)
    except json.JSONDecodeError:
        decoded = pickle.loads(zlib.decompress(base64.b64decode(raw_private.encode("utf-8"))))
        return json.loads(decoded)


def _parse_functional_case(case: dict[str, Any]) -> tuple[list[Any], Any]:
    args = [json.loads(arg_line) for arg_line in case["input"].split("\n")]
    expected = json.loads(case["output"])
    return args, expected


def _build_lcb_harness(entry_point: str, cases: list[tuple[list[Any], Any]]) -> str:
    payload = json.dumps(cases, ensure_ascii=False)
    return (
        f"_LCB_CASES = json.loads({payload!r})\n"
        f"_fn = getattr(Solution(), {entry_point!r}) if 'Solution' in globals() else {entry_point}\n"
        "for _idx, (_args, _expected) in enumerate(_LCB_CASES):\n"
        "    _actual = _fn(*copy.deepcopy(_args))\n"
        "    if isinstance(_expected, float):\n"
        "        assert math.isclose(_actual, _expected, rel_tol=1e-5, abs_tol=1e-5), "
        "f'case {_idx}: expected {_expected}, got {_actual}'\n"
        "    else:\n"
        "        assert _actual == _expected, "
        "f'case {_idx}: expected {_expected!r}, got {_actual!r}'\n"
    )


def _stride_select(cases: list[dict[str, Any]], max_count: int) -> list[dict[str, Any]]:
    """按用例规模排序后均匀抽样，兼顾小边界用例与较大规模用例，同时控制仓库体积。"""
    ordered = sorted(cases, key=lambda c: len(c["input"]) + len(c["output"]))
    if len(ordered) <= max_count:
        return ordered
    indices = [round(i * (len(ordered) - 1) / (max_count - 1)) for i in range(max_count)]
    seen: set[int] = set()
    selected: list[dict[str, Any]] = []
    for idx in indices:
        if idx not in seen:
            seen.add(idx)
            selected.append(ordered[idx])
    return selected


def fetch_livecodebench_v6(
    sample_count: int = 36,
    seed: int = 42,
    max_private_cases: int = 20,
    max_case_bytes: int = 8000,
) -> list[dict[str, Any]]:
    print(f"[2/2] Streaming LiveCodeBench v6 from {LIVECODEBENCH_V6_URL} ...")
    req = urllib.request.Request(
        LIVECODEBENCH_V6_URL, headers={"User-Agent": "hetero-agent-eval/0.2"}
    )

    by_diff: dict[str, list[dict[str, Any]]] = {"easy": [], "medium": [], "hard": []}
    with urllib.request.urlopen(req, timeout=90) as resp:
        for raw_line in resp:
            if not raw_line.strip():
                continue
            item = json.loads(raw_line.decode("utf-8"))
            if item.get("platform") != "leetcode":
                continue
            starter = item.get("starter_code", "")
            meta = (
                json.loads(item["metadata"])
                if isinstance(item.get("metadata"), str)
                else (item.get("metadata") or {})
            )
            func_name = meta.get("func_name", "")
            if (
                "class Solution:" not in starter
                or not func_name
                or "TreeNode" in starter
                or "ListNode" in starter
            ):
                continue

            pub_raw = json.loads(item["public_test_cases"])
            priv_raw = _decode_lcb_private_cases(item["private_test_cases"])
            priv_filtered = [
                c
                for c in priv_raw
                if c.get("testtype") == "functional"
                and (len(c["input"]) + len(c["output"])) <= max_case_bytes
            ]
            pub_filtered = [c for c in pub_raw if c.get("testtype") == "functional"]

            if not pub_filtered or len(priv_filtered) < 3:
                continue

            diff = item.get("difficulty", "medium")
            if diff in by_diff:
                by_diff[diff].append(
                    {
                        "raw": item,
                        "func_name": func_name,
                        "pub": pub_filtered,
                        "priv": priv_filtered,
                    }
                )

    # 分层等额抽样（默认 36 题 = 12 easy + 12 medium + 12 hard）
    rng = random.Random(seed)
    base_quota = sample_count // 3
    quotas = {
        "easy": base_quota,
        "medium": sample_count - 2 * base_quota,
        "hard": base_quota,
    }

    chosen: list[dict[str, Any]] = []
    for diff in ("easy", "medium", "hard"):
        pool = sorted(by_diff[diff], key=lambda x: str(x["raw"]["question_id"]))
        if len(pool) < quotas[diff]:
            raise RuntimeError(
                f"LiveCodeBench v6 {diff} 可用题量不足: {len(pool)} < {quotas[diff]}"
            )
        chosen.extend(rng.sample(pool, quotas[diff]))

    tasks: list[dict[str, Any]] = []
    for entry in chosen:
        raw = entry["raw"]
        func_name = entry["func_name"]
        pub_cases = [_parse_functional_case(c) for c in entry["pub"]]
        priv_selected = _stride_select(entry["priv"], max_private_cases)
        priv_cases = [_parse_functional_case(c) for c in priv_selected]

        public_tests = _build_lcb_harness(func_name, pub_cases)
        # 最终评测要求同时通过公开样例与隐藏测试集；推理阶段仅暴露 public_tests
        test_code = _build_lcb_harness(func_name, pub_cases + priv_cases)

        # 语法校验生成的 harness
        ast.parse(public_tests)
        ast.parse(test_code)

        prompt = (
            f"# {raw['question_title']} (LiveCodeBench v6 / {raw['difficulty']})\n\n"
            f"{raw['question_content'].strip()}\n\n"
            "请基于以下 Starter Code 完成实现（保持 `class Solution` 与方法签名不变）：\n\n"
            f"```python\n{raw['starter_code'].rstrip()}\n```\n"
        )

        tasks.append(
            {
                "task_id": f"LCB/{raw['question_id']}",
                "source": "livecodebench_v6",
                "difficulty": raw["difficulty"],
                "entry_point": func_name,
                "prompt": prompt,
                "setup_code": "",
                "public_tests": public_tests,
                "test_code": test_code,
                "metadata": {
                    "question_title": raw["question_title"],
                    "contest_id": raw.get("contest_id", ""),
                    "contest_date": raw.get("contest_date", ""),
                    "num_public_cases": len(pub_cases),
                    "num_private_cases": len(priv_cases),
                },
            }
        )

    diff_counts = Counter(t["difficulty"] for t in tasks)
    print(f"  -> LiveCodeBench v6 ready: {len(tasks)} tasks ({dict(diff_counts)})")
    return tasks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="构建 200 题标准评测集（HumanEval 全量 164 题 + LiveCodeBench v6 抽样 36 题）"
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "data" / "benchmark_200.jsonl"),
        help="输出 JSONL 路径",
    )
    parser.add_argument(
        "--lcb-count",
        type=int,
        default=36,
        help="从 LiveCodeBench v6 抽样的题目数量（默认 36，按难度分层等额抽样）",
    )
    parser.add_argument(
        "--max-private-cases",
        type=int,
        default=20,
        help="每道 LiveCodeBench 题目保留的隐藏用例上限（默认 20）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="抽样随机种子",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="跳过 HumanEval 标准解子进程验证（默认开启验证）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    humaneval_tasks = fetch_humaneval(verify=not args.skip_verify)
    lcb_tasks = fetch_livecodebench_v6(
        sample_count=args.lcb_count,
        seed=args.seed,
        max_private_cases=args.max_private_cases,
    )
    all_tasks = humaneval_tasks + lcb_tasks

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for task in all_tasks:
            f.write(json.dumps(task, ensure_ascii=False) + "\n")

    size_kb = out_path.stat().st_size / 1024
    print(f"\nDone: wrote {len(all_tasks)} tasks -> {out_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
