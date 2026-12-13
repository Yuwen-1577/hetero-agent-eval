from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import statistics
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipelines import _has_substantive_public_tests

# BPE 经验换算系数（英文题面 + Python 代码均值约 3.6 chars/token）
CHARS_PER_TOKEN = 3.6


def _inv_norm_cdf(p: float) -> float:
    """标准正态分位点近似（Acklam 算法，纯标准库实现，用于高斯 Copula 关联失效建模）。"""
    if p <= 0.0:
        return -8.0
    if p >= 1.0:
        return 8.0
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
        ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
    )


@dataclass(frozen=True)
class TaskProfile:
    task_id: str
    stratum: str  # humaneval | lcb_easy | lcb_medium | lcb_hard
    prompt_tokens: int
    has_substantive_public_tests: bool


@dataclass(frozen=True)
class PilotRegime:
    name: str
    label: str
    small_in_price_1m: float
    small_out_price_1m: float
    frontier_in_price_1m: float
    frontier_out_price_1m: float
    small_corr_rho: float
    small_frontier_corr: float
    # 分层设定参数（假设值，用于参数敏感性分析，非真实跑分）
    small_pass_prob: dict[str, float]
    frontier_pass_prob: dict[str, float]
    small_draft_out_tokens: dict[str, int]
    frontier_direct_out_tokens: dict[str, int]
    judge_select_out_tokens: int
    judge_patch_out_scale: float
    public_fp_substantive: float
    public_fp_smoke_only: float
    vote_minority_win_prob: float
    vote_majority_keep_prob: float
    judge_select_acc_when_f_ok: float
    judge_select_acc_when_f_fail: float
    unpruned_anchoring_factor: float
    fast_exit_agree_when_all_true: float
    fast_exit_agree_when_has_false: float


def load_task_profiles(dataset_path: Path) -> list[TaskProfile]:
    profiles: list[TaskProfile] = []
    with dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            src = item.get("source", "humaneval")
            diff = item.get("difficulty", "standard")
            stratum = "humaneval" if src == "humaneval" else f"lcb_{diff}"
            prompt_tokens = max(32, round(len(item["prompt"]) / CHARS_PER_TOKEN))
            has_pub = _has_substantive_public_tests(item.get("public_tests", ""))
            profiles.append(
                TaskProfile(
                    task_id=item["task_id"],
                    stratum=stratum,
                    prompt_tokens=prompt_tokens,
                    has_substantive_public_tests=has_pub,
                )
            )
    return profiles


def audit_dataset(profiles: list[TaskProfile]) -> dict[str, Any]:
    by_stratum: dict[str, list[TaskProfile]] = defaultdict(list)
    for p in profiles:
        by_stratum[p.stratum].append(p)

    order = ("humaneval", "lcb_easy", "lcb_medium", "lcb_hard")
    rows: list[dict[str, Any]] = []
    for st in order:
        items = by_stratum.get(st, [])
        if not items:
            continue
        toks = [x.prompt_tokens for x in items]
        pub_cnt = sum(1 for x in items if x.has_substantive_public_tests)
        rows.append(
            {
                "stratum": st,
                "count": len(items),
                "mean_prompt_tokens": round(statistics.mean(toks), 1),
                "median_prompt_tokens": round(statistics.median(toks), 1),
                "max_prompt_tokens": max(toks),
                "substantive_public_count": pub_cnt,
                "substantive_public_ratio": round(pub_cnt / len(items), 4),
            }
        )
    all_toks = [p.prompt_tokens for p in profiles]
    all_pub = sum(1 for p in profiles if p.has_substantive_public_tests)
    return {
        "total_tasks": len(profiles),
        "overall_mean_prompt_tokens": round(statistics.mean(all_toks), 1),
        "overall_substantive_public_count": all_pub,
        "overall_substantive_public_ratio": round(all_pub / len(profiles), 4),
        "strata": rows,
    }


def _cost(in_tok: float, out_tok: float, p_in: float, p_out: float) -> float:
    return (in_tok / 1_000_000.0) * p_in + (out_tok / 1_000_000.0) * p_out


def simulate_regime(
    profiles: list[TaskProfile],
    regime: PilotRegime,
    trials: int = 50,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """在 200 题真实 Prompt 分布上执行多轮关联失效蒙特卡洛模拟。"""
    rng = random.Random(seed)
    pipelines = (
        "single_small",
        "multi_small_vote",
        "hetero_judge",
        "hetero_gated_safe",
        "hetero_gated_fast",
        "single_frontier",
    )
    acc: dict[str, dict[str, float]] = {
        p: defaultdict(float) for p in pipelines
    }

    total_instances = len(profiles) * trials
    rho = max(0.0, min(0.999, regime.small_corr_rho))
    rho_sf = max(0.0, min(0.999, regime.small_frontier_corr))

    small_thresholds = {
        st: _inv_norm_cdf(prob) for st, prob in regime.small_pass_prob.items()
    }
    frontier_thresholds = {
        st: _inv_norm_cdf(prob) for st, prob in regime.frontier_pass_prob.items()
    }

    system_overhead = 80
    vote_overhead = 120
    judge_overhead = 180

    for _ in range(trials):
        for prof in profiles:
            st = prof.stratum
            p_tok = prof.prompt_tokens
            draft_out = regime.small_draft_out_tokens[st]
            frontier_out = regime.frontier_direct_out_tokens[st]

            # 共享题目难度潜变量 -> 同时驱动小模型组相关性与前沿模型难度相关性
            z_shared = rng.gauss(0.0, 1.0)
            small_ok: list[bool] = []
            for _m in range(3):
                s_val = math.sqrt(rho) * z_shared + math.sqrt(1.0 - rho) * rng.gauss(0.0, 1.0)
                small_ok.append(s_val < small_thresholds[st])

            f_val = math.sqrt(rho_sf) * z_shared + math.sqrt(1.0 - rho_sf) * rng.gauss(0.0, 1.0)
            frontier_direct_ok = f_val < frontier_thresholds[st]

            # 公开样例预检通过情况
            fp_rate = (
                regime.public_fp_substantive
                if prof.has_substantive_public_tests
                else regime.public_fp_smoke_only
            )
            pub_pass = [True if ok else (rng.random() < fp_rate) for ok in small_ok]
            n_ok = sum(small_ok)
            n_pub = sum(pub_pass)
            oracle_ok = n_ok > 0

            # 3 个小模型并行出草稿的公共 Token 开销
            draft_small_in = 3 * (p_tok + system_overhead)
            draft_small_out = 3 * draft_out

            # --- 1. single_small ---
            s1_in = p_tok + system_overhead
            s1_out = draft_out
            acc["single_small"]["passed"] += 1.0 if small_ok[0] else 0.0
            acc["single_small"]["small_in"] += s1_in
            acc["single_small"]["small_out"] += s1_out
            acc["single_small"]["cost"] += _cost(
                s1_in, s1_out, regime.small_in_price_1m, regime.small_out_price_1m
            )

            # --- 2. multi_small_vote ---
            vote_in = draft_small_in + 3 * (p_tok + 3 * draft_out + vote_overhead)
            vote_out = draft_small_out + 3 * 90
            if n_ok == 3:
                vote_ok = True
            elif n_ok == 0:
                vote_ok = False
            elif n_ok == 2:
                vote_ok = rng.random() < regime.vote_majority_keep_prob
            else:  # n_ok == 1 (少数正解对抗 2 个错解，最易出现附和失误)
                vote_ok = rng.random() < regime.vote_minority_win_prob
            acc["multi_small_vote"]["passed"] += 1.0 if vote_ok else 0.0
            acc["multi_small_vote"]["oracle"] += 1.0 if oracle_ok else 0.0
            if oracle_ok and not vote_ok:
                acc["multi_small_vote"]["solvable_lost"] += 1.0
            acc["multi_small_vote"]["small_in"] += vote_in
            acc["multi_small_vote"]["small_out"] += vote_out
            acc["multi_small_vote"]["cost"] += _cost(
                vote_in, vote_out, regime.small_in_price_1m, regime.small_out_price_1m
            )

            # --- 3. single_frontier ---
            sf_in = p_tok + system_overhead
            sf_out = frontier_out
            acc["single_frontier"]["passed"] += 1.0 if frontier_direct_ok else 0.0
            acc["single_frontier"]["frontier_in"] += sf_in
            acc["single_frontier"]["frontier_out"] += sf_out
            acc["single_frontier"]["cost"] += _cost(
                sf_in, sf_out, regime.frontier_in_price_1m, regime.frontier_out_price_1m
            )

            # --- 4. hetero_judge (无条件全量 3 草稿送审) ---
            hj_f_in = p_tok + 3 * draft_out + judge_overhead
            eff_select_acc = (
                regime.judge_select_acc_when_f_ok
                if frontier_direct_ok
                else regime.judge_select_acc_when_f_fail
            )
            if oracle_ok:
                if rng.random() < eff_select_acc:
                    hj_ok = True
                    hj_f_out = regime.judge_select_out_tokens
                    acc["hetero_judge"]["select_cnt"] += 1.0
                else:
                    # 裁判未直接选中正解，误选错解或尝试修补
                    hj_f_out = round(frontier_out * regime.judge_patch_out_scale)
                    hj_ok = frontier_direct_ok and (
                        rng.random() < regime.unpruned_anchoring_factor
                    )
                    acc["hetero_judge"]["patch_cnt"] += 1.0
            else:
                hj_f_out = round(frontier_out * regime.judge_patch_out_scale)
                hj_ok = frontier_direct_ok and (
                    rng.random() < regime.unpruned_anchoring_factor
                )
                acc["hetero_judge"]["patch_cnt"] += 1.0

            acc["hetero_judge"]["passed"] += 1.0 if hj_ok else 0.0
            acc["hetero_judge"]["oracle"] += 1.0 if oracle_ok else 0.0
            acc["hetero_judge"]["small_in"] += draft_small_in
            acc["hetero_judge"]["small_out"] += draft_small_out
            acc["hetero_judge"]["frontier_in"] += hj_f_in
            acc["hetero_judge"]["frontier_out"] += hj_f_out
            acc["hetero_judge"]["sent_drafts"] += 3.0
            acc["hetero_judge"]["cost"] += _cost(
                draft_small_in,
                draft_small_out,
                regime.small_in_price_1m,
                regime.small_out_price_1m,
            ) + _cost(
                hj_f_in,
                hj_f_out,
                regime.frontier_in_price_1m,
                regime.frontier_out_price_1m,
            )

            # --- 5 & 6. hetero_gated (safe: fast_exit=False / fast: fast_exit=True) ---
            # 模拟去重后送审的通过公开样例草稿数
            if n_pub == 0:
                unique_pub = 0
            elif n_pub == 1:
                unique_pub = 1
            elif n_pub == 2:
                unique_pub = 1 if (n_ok >= 2 and rng.random() < 0.45) else 2
            else:
                unique_pub = 1 if (n_ok == 3 and rng.random() < 0.35) else (
                    2 if rng.random() < 0.55 else 3
                )

            passing_has_ok = any(ok and pp for ok, pp in zip(small_ok, pub_pass))
            agree_for_fast = (
                prof.has_substantive_public_tests
                and n_pub == 3
                and (
                    (rng.random() < regime.fast_exit_agree_when_all_true)
                    if n_ok == 3
                    else (rng.random() < regime.fast_exit_agree_when_has_false)
                )
            )

            for variant, allow_fast in (("hetero_gated_safe", False), ("hetero_gated_fast", True)):
                if allow_fast and agree_for_fast:
                    # 触发早退：0 Frontier Tokens；若全对则必过，否则按通过池内正确占比决定
                    g_ok = True if n_ok == 3 else (rng.random() < (n_ok / 3.0))
                    g_f_in = 0
                    g_f_out = 0
                    sent = 0
                    acc[variant]["fast_exit_cnt"] += 1.0
                elif unique_pub == 0:
                    # 全败直转前沿干净直解：无草稿 Prompt 膨胀，无锚定干扰
                    g_ok = frontier_direct_ok
                    g_f_in = p_tok + system_overhead + 30
                    g_f_out = frontier_out
                    sent = 0
                    acc[variant]["escalate_cnt"] += 1.0
                else:
                    g_f_in = p_tok + unique_pub * draft_out + judge_overhead
                    sent = unique_pub
                    if passing_has_ok:
                        if rng.random() < eff_select_acc:
                            g_ok = True
                            g_f_out = regime.judge_select_out_tokens
                            acc[variant]["select_cnt"] += 1.0
                        else:
                            g_f_out = round(frontier_out * regime.judge_patch_out_scale)
                            g_ok = frontier_direct_ok
                            acc[variant]["patch_cnt"] += 1.0
                    else:
                        # 公开样例存在假阳性，需裁判识别并修补
                        g_f_out = round(frontier_out * regime.judge_patch_out_scale)
                        g_ok = frontier_direct_ok and (rng.random() < 0.97)
                        acc[variant]["patch_cnt"] += 1.0

                acc[variant]["passed"] += 1.0 if g_ok else 0.0
                acc[variant]["oracle"] += 1.0 if oracle_ok else 0.0
                acc[variant]["small_in"] += draft_small_in
                acc[variant]["small_out"] += draft_small_out
                acc[variant]["frontier_in"] += g_f_in
                acc[variant]["frontier_out"] += g_f_out
                acc[variant]["sent_drafts"] += sent
                acc[variant]["cost"] += _cost(
                    draft_small_in,
                    draft_small_out,
                    regime.small_in_price_1m,
                    regime.small_out_price_1m,
                ) + _cost(
                    g_f_in,
                    g_f_out,
                    regime.frontier_in_price_1m,
                    regime.frontier_out_price_1m,
                )

    summary: dict[str, dict[str, float]] = {}
    sf_cost = acc["single_frontier"]["cost"] / total_instances
    sf_out = acc["single_frontier"]["frontier_out"] / total_instances
    for p in pipelines:
        m = acc[p]
        s_in = m["small_in"] / total_instances
        s_out = m["small_out"] / total_instances
        f_in = m["frontier_in"] / total_instances
        f_out = m["frontier_out"] / total_instances
        tot_tok = s_in + s_out + f_in + f_out
        avg_cost = m["cost"] / total_instances
        oracle_rate = m["oracle"] / total_instances
        summary[p] = {
            "pass_at_1": m["passed"] / total_instances,
            "oracle_pass_k": oracle_rate,
            "small_avg_tokens": s_in + s_out,
            "frontier_avg_in": f_in,
            "frontier_avg_out": f_out,
            "frontier_avg_tokens": f_in + f_out,
            "frontier_token_ratio": ((f_in + f_out) / tot_tok) if tot_tok > 0 else 0.0,
            "cost_per_200_usd": avg_cost * len(profiles),
            "cost_saving_vs_frontier": (1.0 - avg_cost / sf_cost) if sf_cost > 0 else 0.0,
            "frontier_out_saving": (1.0 - f_out / sf_out) if sf_out > 0 else 0.0,
            "avg_sent_drafts": m["sent_drafts"] / total_instances,
            "fast_exit_rate": m["fast_exit_cnt"] / total_instances,
            "escalate_rate": m["escalate_cnt"] / total_instances,
            "select_rate": m["select_cnt"] / total_instances,
            "patch_rate": m["patch_cnt"] / total_instances,
            "vote_loss_on_solvable": (
                m["solvable_lost"] / m["oracle"] if m["oracle"] > 0 else 0.0
            ),
        }
    return summary


def default_regimes() -> list[PilotRegime]:
    base_small_pass = {
        "humaneval": 0.72,
        "lcb_easy": 0.62,
        "lcb_medium": 0.30,
        "lcb_hard": 0.08,
    }
    base_frontier_pass_chat = {
        "humaneval": 0.90,
        "lcb_easy": 0.85,
        "lcb_medium": 0.58,
        "lcb_hard": 0.25,
    }
    base_frontier_pass_reason = {
        "humaneval": 0.94,
        "lcb_easy": 0.92,
        "lcb_medium": 0.74,
        "lcb_hard": 0.42,
    }
    base_draft_out = {
        "humaneval": 200,
        "lcb_easy": 260,
        "lcb_medium": 360,
        "lcb_hard": 460,
    }

    regime_chat = PilotRegime(
        name="regime_a_chat_frontier",
        label="场景 A：常规对话前沿模型（如 GPT-4o 级别，中等输出长度，In/Out = `$2.5/$10`）",
        small_in_price_1m=0.08,
        small_out_price_1m=0.16,
        frontier_in_price_1m=2.50,
        frontier_out_price_1m=10.00,
        small_corr_rho=0.45,
        small_frontier_corr=0.50,
        small_pass_prob=base_small_pass,
        frontier_pass_prob=base_frontier_pass_chat,
        small_draft_out_tokens=base_draft_out,
        frontier_direct_out_tokens={
            "humaneval": 240,
            "lcb_easy": 320,
            "lcb_medium": 480,
            "lcb_hard": 640,
        },
        judge_select_out_tokens=70,
        judge_patch_out_scale=0.90,
        public_fp_substantive=0.35,
        public_fp_smoke_only=0.85,
        vote_minority_win_prob=0.25,
        vote_majority_keep_prob=0.85,
        judge_select_acc_when_f_ok=0.95,
        judge_select_acc_when_f_fail=0.60,
        unpruned_anchoring_factor=0.95,
        fast_exit_agree_when_all_true=0.65,
        fast_exit_agree_when_has_false=0.18,
    )

    regime_reasoning = PilotRegime(
        name="regime_b_reasoning_frontier",
        label="场景 B：长思维链推理前沿模型（如 R1 / o3-mini 级别，长 CoT 输出，In/Out = `$1.1/$4.4`）",
        small_in_price_1m=0.08,
        small_out_price_1m=0.16,
        frontier_in_price_1m=1.10,
        frontier_out_price_1m=4.40,
        small_corr_rho=0.45,
        small_frontier_corr=0.50,
        small_pass_prob=base_small_pass,
        frontier_pass_prob=base_frontier_pass_reason,
        small_draft_out_tokens=base_draft_out,
        frontier_direct_out_tokens={
            "humaneval": 900,
            "lcb_easy": 1200,
            "lcb_medium": 2000,
            "lcb_hard": 2800,
        },
        judge_select_out_tokens=220,
        judge_patch_out_scale=0.85,
        public_fp_substantive=0.35,
        public_fp_smoke_only=0.85,
        vote_minority_win_prob=0.25,
        vote_majority_keep_prob=0.85,
        judge_select_acc_when_f_ok=0.96,
        judge_select_acc_when_f_fail=0.65,
        unpruned_anchoring_factor=0.96,
        fast_exit_agree_when_all_true=0.65,
        fast_exit_agree_when_has_false=0.18,
    )
    return [regime_chat, regime_reasoning]


def render_markdown_report(
    audit: dict[str, Any],
    regime_results: list[tuple[PilotRegime, dict[str, dict[str, float]]]],
    rho_sweep: list[tuple[float, dict[str, dict[str, float]]]],
    trials: int,
    seed: int,
) -> str:
    lines: list[str] = [
        "# 模拟预实验与 200 题预算测算报告（Simulated Pilot）",
        "",
        "> 重要声明：本报告第一部分为对 `data/benchmark_200.jsonl` 200 道真实题目的客观静态审计；",
        "> 第二、三部分为基于高斯 Copula 关联失效模型的**参数化蒙特卡洛模拟预实验**（每场景 50 轮 × 200 题 = 10,000 次样本，固定种子 `seed=42`），",
        "> 仅用于正式调用云端 API 前的费用预算测算、机制边界排查与消融假设提出，**绝非真实大语言模型跑分**。",
        "",
        "## 1. 200 题基准集静态审计（实测数据）",
        "",
        f"- 题集规模：`{audit['total_tasks']}` 题，平均题面长度约 `{audit['overall_mean_prompt_tokens']:.1f}` Tokens（按 `{CHARS_PER_TOKEN}` chars/token 估算）。",
        f"- 实质公开断言覆盖率：`{audit['overall_substantive_public_count']}/{audit['total_tasks']}`"
        f"（`{audit['overall_substantive_public_ratio']:.1%}`）；其余 `{audit['total_tasks'] - audit['overall_substantive_public_count']}` 道 HumanEval 题仅作 `assert callable(...)` 冒烟检查，不触发隐藏测试泄漏。",
        "",
        "| 数据分层 | 题量 | 平均 Prompt Tokens | 中位 Prompt Tokens | 最大 Prompt Tokens | 含实质公开断言题数 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in audit["strata"]:
        lines.append(
            f"| `{row['stratum']}` | {row['count']} | {row['mean_prompt_tokens']:.1f} | "
            f"{row['median_prompt_tokens']:.1f} | {row['max_prompt_tokens']} | "
            f"{row['substantive_public_count']}/{row['count']} ({row['substantive_public_ratio']:.1%}) |"
        )

    lines.extend(["", "## 2. 参数化模拟预实验：两种前沿模型计费形态对比", ""])
    lines.append(
        f"复现命令：`python scripts/run_pilot_sim.py --trials {trials} --seed {seed}`"
    )

    pipe_order = (
        ("single_small", "单小模型基线"),
        ("multi_small_vote", "多小模型投票"),
        ("hetero_judge", "异构裁判（全量草稿）"),
        ("hetero_gated_safe", "门控剪枝（保守，无早退）"),
        ("hetero_gated_fast", "门控剪枝（含置信早退）"),
        ("single_frontier", "单前沿模型直出（上界）"),
    )

    for regime, res in regime_results:
        lines.extend(["", f"### {regime.label}", ""])
        lines.append(
            f"关键设定：小模型相关性 $\\rho = {regime.small_corr_rho:.2f}$，"
            f"公开单测假阳性率（实质断言 / 仅冒烟）= `{regime.public_fp_substantive:.2f} / {regime.public_fp_smoke_only:.2f}`，"
            f"小模型单价 `${regime.small_in_price_1m}/${regime.small_out_price_1m}` per 1M，"
            f"前沿模型单价 `${regime.frontier_in_price_1m}/${regime.frontier_out_price_1m}` per 1M。"
        )
        lines.append("")
        lines.append(
            "| 路线 | 模拟 Pass@1 | 模拟 Oracle | 前沿 Tokens/题 (In/Out) | 前沿输出节省 | 200 题预算 (USD) | 较单前沿费用节省 |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for key, _desc in pipe_order:
            s = res[key]
            oracle_s = (
                f"{s['oracle_pass_k']:.1%}"
                if key not in {"single_small", "single_frontier"}
                else "-"
            )
            f_io = f"{s['frontier_avg_tokens']:.0f} ({s['frontier_avg_in']:.0f}/{s['frontier_avg_out']:.0f})"
            out_sav = f"{s['frontier_out_saving']:+.1%}" if key != "single_frontier" else "-"
            cost_sav = (
                f"{s['cost_saving_vs_frontier']:+.1%}" if key != "single_frontier" else "-"
            )
            lines.append(
                f"| `{key}` | {s['pass_at_1']:.2%} | {oracle_s} | {f_io} | "
                f"{out_sav} | ${s['cost_per_200_usd']:.3f} | {cost_sav} |"
            )

        hg_safe = res["hetero_gated_safe"]
        hg_fast = res["hetero_gated_fast"]
        mv = res["multi_small_vote"]
        lines.append("")
        lines.append(
            f"- 机制诊断：`multi_small_vote` 在候选池含正解时的模拟附和失误率为 `{mv['vote_loss_on_solvable']:.1%}`；"
            f"`hetero_gated_safe` 平均送审草稿数由 `3.00` 压缩至 `{hg_safe['avg_sent_drafts']:.2f}`"
            f"（其中全败直转比例 `{hg_safe['escalate_rate']:.1%}`）；"
            f"`hetero_gated_fast` 触发早退跳过前沿模型的比例为 `{hg_fast['fast_exit_rate']:.1%}`。"
        )

    lines.extend(
        [
            "",
            "## 3. 小模型同质化相关性敏感性扫描（基于场景 B 长思维链前沿模型）",
            "",
            "通过扫描小模型间错误相关性 $\\rho \\in \\{0.0, 0.25, 0.50, 0.75, 0.90\\}$，验证异构小模型池（低 $\\rho$）与同质小模型池（高 $\\rho$）对协作上限和成本节省的影响：",
            "",
            "| 小模型相关性 $\\rho$ | Oracle Pass@3 | `multi_small_vote` | `hetero_judge` Pass@1 / 省费 | `hetero_gated_safe` Pass@1 / 省费 | `hetero_gated_fast` Pass@1 / 省费 |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for rho_val, res in rho_sweep:
        hj = res["hetero_judge"]
        hs = res["hetero_gated_safe"]
        hf = res["hetero_gated_fast"]
        mv = res["multi_small_vote"]
        lines.append(
            f"| `{rho_val:.2f}` | {hj['oracle_pass_k']:.2%} | {mv['pass_at_1']:.2%} | "
            f"{hj['pass_at_1']:.2%} / {hj['cost_saving_vs_frontier']:+.1%} | "
            f"{hs['pass_at_1']:.2%} / {hs['cost_saving_vs_frontier']:+.1%} | "
            f"{hf['pass_at_1']:.2%} / {hf['cost_saving_vs_frontier']:+.1%} |"
        )

    lines.extend(
        [
            "",
            "## 4. 预实验引出的工程修正与待实测假设（H1–H4）",
            "",
            "1. **H1（输出长度决定收益边界）**：面对输出较短的常规对话前沿模型（场景 A），基础版 `hetero_judge` 把 3 份完整草稿无条件塞入裁判 Prompt 会引发显著的 Input Token 膨胀，按真实美元账单甚至可能几乎不省钱；必须配合 `hetero_gated` 的失败草稿剪枝、去重与置信早退，或面向长思维链推理型前沿模型（场景 B），异构协作的成本优势才会充分显现。",
            "2. **H2（小模型投票附和损耗）**：当候选池中仅 1 个小模型写出正解时，`multi_small_vote` 在高相关性与多数附和下容易将正解投掉，使得投票 Pass@1 显著低于 `Oracle Pass@3`；正式实测将重点核验 `analyze_results.py` 输出的真实附和失误率。",
            "3. **H3（异构多样性必要性）**：随着小模型错误相关性 $\\rho$ 从 `0.0` 升至 `0.9`，`Oracle Pass@3` 迅速退化向单小模型基线，导致裁判被迫更多落入 `PATCH/ESCALATE` 分支，省费比例下降。正式实验应优先选用不同模型家族（如 Qwen-Coder + DeepSeek-Coder + Llama）而非同一模型调高温度。",
            "4. **H4（200 题实测预算可控）**：按参考云端单价测算，使用 `--draft-cache` 复用草稿池跑完 200 题全部 5 组路线的总预算约在 `$1–$3` 量级，适合先以 `--limit 20` 做小样本真实验证再推进全量 200 题。",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="对 200 题基准集执行静态 Token/预算审计与参数化关联失效模拟预实验"
    )
    parser.add_argument(
        "--dataset",
        default=str(PROJECT_ROOT / "data" / "benchmark_200.jsonl"),
        help="基准集 JSONL 路径",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=50,
        help="蒙特卡洛重复轮数（每轮遍历 200 题）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子",
    )
    parser.add_argument(
        "--report-out",
        default=str(PROJECT_ROOT / "docs" / "pilot_simulation.md"),
        help="Markdown 预实验报告输出路径",
    )
    parser.add_argument(
        "--json-out",
        default=str(PROJECT_ROOT / "results" / "pilot_simulation.json"),
        help="结构化 JSON 明细输出路径",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    profiles = load_task_profiles(Path(args.dataset))
    audit = audit_dataset(profiles)

    regimes = default_regimes()
    regime_results = [
        (reg, simulate_regime(profiles, reg, trials=args.trials, seed=args.seed))
        for reg in regimes
    ]

    # 基于场景 B（推理型前沿模型）扫描小模型相关性 rho
    base_reason = regimes[1]
    rho_values = (0.0, 0.25, 0.50, 0.75, 0.90)
    rho_sweep: list[tuple[float, dict[str, dict[str, float]]]] = []
    for rho in rho_values:
        varied = PilotRegime(**{**base_reason.__dict__, "small_corr_rho": rho})
        rho_sweep.append(
            (rho, simulate_regime(profiles, varied, trials=args.trials, seed=args.seed))
        )

    report_md = render_markdown_report(
        audit=audit,
        regime_results=regime_results,
        rho_sweep=rho_sweep,
        trials=args.trials,
        seed=args.seed,
    )

    report_path = Path(args.report_out)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_md, encoding="utf-8")

    json_path = Path(args.json_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "disclaimer": "Parametric Monte Carlo simulation on real 200-task prompt profiles; NOT real LLM benchmark scores.",
        "seed": args.seed,
        "trials": args.trials,
        "audit": audit,
        "regimes": {reg.name: res for reg, res in regime_results},
        "rho_sweep": {f"{rho:.2f}": res for rho, res in rho_sweep},
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(report_md)
    print(f"Saved report -> {report_path}")
    print(f"Saved JSON   -> {json_path}")


if __name__ == "__main__":
    main()
