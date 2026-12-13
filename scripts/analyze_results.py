from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

PIPELINE_ORDER = (
    "single_small",
    "multi_small_vote",
    "hetero_judge",
    "hetero_gated",
    "single_frontier",
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def discover_latest_runs(results_dir: Path, include_mock: bool = False) -> list[Path]:
    """按实验路线自动选取 results/ 下最新的一份 JSONL 记录。"""
    latest_by_pipe: dict[str, Path] = {}
    for path in sorted(results_dir.glob("*.jsonl")):
        if not include_mock and path.stem.endswith("_mock"):
            continue
        rows = load_jsonl(path)
        if not rows or "pipeline" not in rows[0]:
            continue
        pipe = str(rows[0]["pipeline"])
        latest_by_pipe[pipe] = path
    ordered = [latest_by_pipe[p] for p in PIPELINE_ORDER if p in latest_by_pipe]
    for pipe, p in latest_by_pipe.items():
        if pipe not in PIPELINE_ORDER:
            ordered.append(p)
    return ordered


def summarize_run(path: Path) -> dict[str, Any]:
    rows = load_jsonl(path)
    if not rows:
        raise ValueError(f"结果文件为空: {path}")

    n = len(rows)
    pipeline = str(rows[0]["pipeline"])
    is_mock = any(bool(r.get("mock")) for r in rows)
    passed = sum(1 for r in rows if r.get("passed"))

    small_prompt = sum(int(r["usage"]["small_prompt_tokens"]) for r in rows)
    small_comp = sum(int(r["usage"]["small_completion_tokens"]) for r in rows)
    frontier_prompt = sum(int(r["usage"]["frontier_prompt_tokens"]) for r in rows)
    frontier_comp = sum(int(r["usage"]["frontier_completion_tokens"]) for r in rows)
    small_total = small_prompt + small_comp
    frontier_total = frontier_prompt + frontier_comp
    grand_total = small_total + frontier_total

    total_cost_usd = sum(float(r["usage"].get("total_cost_usd", 0.0)) for r in rows)
    frontier_cost_usd = sum(float(r["usage"].get("frontier_cost_usd", 0.0)) for r in rows)

    oracle_rows = [r for r in rows if "oracle_passed" in r.get("trace", {})]
    oracle_passed = sum(1 for r in oracle_rows if r["trace"]["oracle_passed"])
    solvable_rows = [r for r in oracle_rows if r["trace"]["oracle_passed"]]
    unsolvable_rows = [r for r in oracle_rows if not r["trace"]["oracle_passed"]]

    solvable_lost = sum(1 for r in solvable_rows if not r.get("passed"))
    solvable_kept = sum(1 for r in solvable_rows if r.get("passed"))
    unsolvable_rescued = sum(1 for r in unsolvable_rows if r.get("passed"))

    sent_counts = [
        int(r["trace"]["num_sent_to_judge"])
        for r in rows
        if "num_sent_to_judge" in r.get("trace", {})
    ]
    avg_sent_to_judge = (sum(sent_counts) / len(sent_counts)) if sent_counts else None

    decision_counts = Counter(
        r["trace"].get("judge_decision_type")
        for r in rows
        if r.get("trace", {}).get("judge_decision_type")
    )
    error_counts = Counter(
        r.get("error_type") or "UnknownError" for r in rows if not r.get("passed")
    )

    by_bucket: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0})
    for r in rows:
        src = str(r.get("source", "sample"))
        diff = str(r.get("difficulty", "standard"))
        key = src if src == "humaneval" else f"{src}:{diff}"
        by_bucket[key]["total"] += 1
        if r.get("passed"):
            by_bucket[key]["passed"] += 1

    return {
        "file": path.name,
        "pipeline": pipeline,
        "mock": is_mock,
        "n": n,
        "passed": passed,
        "pass_at_1": passed / n,
        "small_avg_tokens": small_total / n,
        "frontier_avg_prompt": frontier_prompt / n,
        "frontier_avg_completion": frontier_comp / n,
        "frontier_avg_tokens": frontier_total / n,
        "frontier_token_ratio": (frontier_total / grand_total) if grand_total > 0 else 0.0,
        "cost_per_100_usd": (total_cost_usd / n) * 100.0,
        "frontier_cost_per_100_usd": (frontier_cost_usd / n) * 100.0,
        "oracle_total": len(oracle_rows),
        "oracle_passed": oracle_passed,
        "solvable_count": len(solvable_rows),
        "solvable_kept": solvable_kept,
        "solvable_lost": solvable_lost,
        "unsolvable_count": len(unsolvable_rows),
        "unsolvable_rescued": unsolvable_rescued,
        "avg_sent_to_judge": avg_sent_to_judge,
        "decision_counts": dict(decision_counts),
        "error_counts": dict(error_counts),
        "by_bucket": dict(by_bucket),
    }


def render_report(summaries: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    if any(s["mock"] for s in summaries):
        lines.append("> NOTE: 以下统计包含 `--mock` 离线桩数据，仅用于检验流水线与统计逻辑，非真实模型跑分。\n")

    frontier_baseline = next(
        (s for s in summaries if s["pipeline"] == "single_frontier"), None
    )
    has_cost = any(s["cost_per_100_usd"] > 0 for s in summaries)

    sec = 1
    lines.append(f"## {sec}. 主指标对比表\n")
    sec += 1

    if has_cost:
        lines.append(
            "| 实验路线 | 题量 | Pass@1 | Oracle Pass@K | 小模型 Tokens/题 | 前沿 Tokens/题 (In/Out) | 前沿 Token 占比 | 估算费用/100题 | 较单前沿费用节省 |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    else:
        lines.append(
            "| 实验路线 | 题量 | Pass@1 | Oracle Pass@K | 小模型 Tokens/题 | 前沿 Tokens/题 (In/Out) | 前沿 Token 占比 | 较单前沿输出节省 |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for s in summaries:
        oracle_str = (
            f"{s['oracle_passed'] / s['oracle_total']:.1%}"
            if s["oracle_total"] > 0
            else "-"
        )
        frontier_io = (
            f"{s['frontier_avg_tokens']:.0f} "
            f"({s['frontier_avg_prompt']:.0f}/{s['frontier_avg_completion']:.0f})"
        )

        if has_cost:
            cost_str = f"${s['cost_per_100_usd']:.3f}"
            if (
                frontier_baseline is not None
                and frontier_baseline["cost_per_100_usd"] > 0
                and s["pipeline"] != "single_frontier"
            ):
                saving = 1.0 - s["cost_per_100_usd"] / frontier_baseline["cost_per_100_usd"]
                saving_str = f"{saving:+.1%}"
            else:
                saving_str = "-"
            lines.append(
                f"| `{s['pipeline']}` | {s['n']} | {s['pass_at_1']:.2%} ({s['passed']}/{s['n']}) | "
                f"{oracle_str} | {s['small_avg_tokens']:.0f} | {frontier_io} | "
                f"{s['frontier_token_ratio']:.1%} | {cost_str} | {saving_str} |"
            )
        else:
            if (
                frontier_baseline is not None
                and frontier_baseline["frontier_avg_completion"] > 0
                and s["pipeline"] != "single_frontier"
            ):
                comp_saving = (
                    1.0
                    - s["frontier_avg_completion"]
                    / frontier_baseline["frontier_avg_completion"]
                )
                saving_str = f"{comp_saving:+.1%}"
            else:
                saving_str = "-"
            lines.append(
                f"| `{s['pipeline']}` | {s['n']} | {s['pass_at_1']:.2%} ({s['passed']}/{s['n']}) | "
                f"{oracle_str} | {s['small_avg_tokens']:.0f} | {frontier_io} | "
                f"{s['frontier_token_ratio']:.1%} | {saving_str} |"
            )

    all_buckets = sorted({b for s in summaries for b in s["by_bucket"]})
    if len(all_buckets) > 1:
        lines.append(f"\n## {sec}. 按数据来源与难度分层 Pass@1\n")
        sec += 1
        header = "| 实验路线 | " + " | ".join(all_buckets) + " |"
        sep = "| :--- | " + " | ".join([":---:"] * len(all_buckets)) + " |"
        lines.append(header)
        lines.append(sep)
        for s in summaries:
            cells = []
            for b in all_buckets:
                stat = s["by_bucket"].get(b)
                if stat and stat["total"] > 0:
                    cells.append(
                        f"{stat['passed'] / stat['total']:.1%} ({stat['passed']}/{stat['total']})"
                    )
                else:
                    cells.append("-")
            lines.append(f"| `{s['pipeline']}` | " + " | ".join(cells) + " |")

    lines.append(f"\n## {sec}. 协作机制诊断与错因分布\n")
    for s in summaries:
        diag_parts: list[str] = []
        if s["solvable_count"] > 0:
            loss_rate = s["solvable_lost"] / s["solvable_count"]
            keep_rate = s["solvable_kept"] / s["solvable_count"]
            diag_parts.append(
                f"候选含正解保留率 {keep_rate:.1%} ({s['solvable_kept']}/{s['solvable_count']}), "
                f"误选/附和失误率 {loss_rate:.1%} ({s['solvable_lost']}/{s['solvable_count']})"
            )
        if s["unsolvable_count"] > 0 and s["pipeline"] in {"hetero_judge", "hetero_gated"}:
            rescue_rate = s["unsolvable_rescued"] / s["unsolvable_count"]
            diag_parts.append(
                f"全错题修补翻盘率 {rescue_rate:.1%} ({s['unsolvable_rescued']}/{s['unsolvable_count']})"
            )
        if s["avg_sent_to_judge"] is not None:
            diag_parts.append(f"平均送审草稿数 {s['avg_sent_to_judge']:.2f}")
        if s["decision_counts"]:
            dec_str = ", ".join(f"{k}={v}" for k, v in sorted(s["decision_counts"].items()))
            diag_parts.append(f"裁判决策分布: {dec_str}")
        if s["error_counts"]:
            err_str = ", ".join(
                f"{k}={v}" for k, v in sorted(s["error_counts"].items(), key=lambda x: -x[1])
            )
            diag_parts.append(f"错因: {err_str}")
        else:
            diag_parts.append("错因: 无")

        lines.append(f"- `{s['pipeline']}` (`{s['file']}`): " + " | ".join(diag_parts))

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="汇总评测 JSONL 结果，输出 Pass@1、费用估算及小模型附和失误归因报告"
    )
    parser.add_argument(
        "files",
        nargs="*",
        help="要分析的一个或多个结果 JSONL 路径（留空则自动扫描 --results-dir 下各路线最新记录）",
    )
    parser.add_argument(
        "--results-dir",
        default="results",
        help="自动扫描的结果目录（默认 results/）",
    )
    parser.add_argument(
        "--include-mock",
        action="store_true",
        help="自动扫描时包含 *_mock.jsonl 文件",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.files:
        paths = [Path(p) for p in args.files]
    else:
        paths = discover_latest_runs(Path(args.results_dir), include_mock=args.include_mock)

    if not paths:
        print(
            "未找到可分析的 JSONL 结果文件。若需分析离线自测结果，请加 `--include-mock` 或手动传入文件路径。"
        )
        return

    summaries = [summarize_run(p) for p in paths]
    print(render_report(summaries))


if __name__ == "__main__":
    main()
