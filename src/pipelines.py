from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import re
from typing import Any

from src.evaluator import run_unit_test
from src.llm_client import LLMClient, LLMResponse, summarize_usage

_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_VOTE_RE = re.compile(r"VOTE:\s*(\d+)", re.IGNORECASE)
_SELECT_RE = re.compile(r"DECISION:\s*SELECT\s+(\d+)", re.IGNORECASE)

_DRAFT_SYSTEM_PROMPT = (
    "你是一名算法与编程助手。请针对给定题目说明与代码签名，给出完整、可直接运行的 Python 实现。"
    "请保持原函数签名或 `class Solution` 类与方法签名不变，将最终代码放在单个 ```python 代码块中输出。"
)


@dataclass(frozen=True)
class PipelineOutput:
    pipeline: str
    final_code: str
    usage: dict[str, int | float]
    trace: dict[str, Any]


def extract_python_code(raw_text: str, entry_point: str = "") -> str:
    blocks = [b.strip() for b in _CODE_BLOCK_RE.findall(raw_text) if b.strip()]
    if blocks:
        if entry_point:
            matching = [b for b in blocks if f"def {entry_point}" in b]
            if matching:
                return matching[-1]
        return blocks[-1]
    return raw_text.strip()


def _normalize_code_key(code: str) -> str:
    """去除空行与行尾空白用于识别完全等价草稿，避免重复塞入前沿裁判上下文。"""
    lines = [line.rstrip() for line in code.strip().splitlines() if line.strip()]
    return "\n".join(lines)


def _has_substantive_public_tests(public_tests: str) -> bool:
    stripped = public_tests.strip()
    if not stripped:
        return False
    # 纯 `assert callable(...)` 仅做语法/入口冒烟，不具备输入输出验收能力
    return ("==" in stripped) or ("isclose" in stripped) or ("_LCB_CASES" in stripped)


def _generate_draft(client: LLMClient, task: dict[str, Any]) -> tuple[str, LLMResponse]:
    messages = [
        {"role": "system", "content": _DRAFT_SYSTEM_PROMPT},
        {"role": "user", "content": task["prompt"]},
    ]
    resp = client.chat(messages, stage="generate")
    code = extract_python_code(resp.content, task.get("entry_point", ""))
    return code, resp


def generate_small_drafts(
    small_clients: list[LLMClient],
    task: dict[str, Any],
    max_workers: int = 3,
) -> tuple[list[str], list[LLMResponse]]:
    """并行调用小模型池生成候选代码草稿，返回保序的候选列表与原始响应。"""
    workers = max(1, min(max_workers, len(small_clients)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_generate_draft, client, task) for client in small_clients]
        pairs = [f.result() for f in futures]
    codes = [p[0] for p in pairs]
    responses = [p[1] for p in pairs]
    return codes, responses


def run_single_small(
    task: dict[str, Any],
    small_clients: list[LLMClient],
    cached_drafts: tuple[list[str], list[LLMResponse]] | None = None,
) -> PipelineOutput:
    """路线 1：单个小模型直出基线（下界参照）。"""
    primary = small_clients[0]
    if cached_drafts is not None:
        code, resp = cached_drafts[0][0], cached_drafts[1][0]
    else:
        code, resp = _generate_draft(primary, task)
    return PipelineOutput(
        pipeline="single_small",
        final_code=code,
        usage=summarize_usage([resp]),
        trace={"worker": primary.config.name, "from_cache": cached_drafts is not None},
    )


def run_single_frontier(
    task: dict[str, Any],
    frontier_client: LLMClient,
) -> PipelineOutput:
    """上界参照路线：单个前沿模型直出，用于对比 Pass@1 逼近度与绝对成本节省率。"""
    code, resp = _generate_draft(frontier_client, task)
    return PipelineOutput(
        pipeline="single_frontier",
        final_code=code,
        usage=summarize_usage([resp]),
        trace={"worker": frontier_client.config.name},
    )


def run_multi_small_vote(
    task: dict[str, Any],
    small_clients: list[LLMClient],
    max_workers: int = 3,
    cached_drafts: tuple[list[str], list[LLMResponse]] | None = None,
) -> PipelineOutput:
    """路线 2：多个小模型并行生成候选 + 交叉互评多数投票（无外部单测与强模型介入）。"""
    if cached_drafts is not None:
        candidates, draft_resps = cached_drafts
    else:
        candidates, draft_resps = generate_small_drafts(
            small_clients, task, max_workers=max_workers
        )

    candidates_view = "\n\n".join(
        f"[Candidate {idx}]\n```python\n{code}\n```" for idx, code in enumerate(candidates)
    )
    vote_prompt = (
        f"题目说明：\n{task['prompt']}\n\n"
        f"以下是多个模型生成的候选实现：\n{candidates_view}\n\n"
        "请检查各候选的逻辑与边界处理，选出你认为最准确的一项，并在最后一行严格按 `VOTE: <编号>` 输出。"
    )
    vote_messages = [
        {"role": "system", "content": "你是一名代码评审员，请客观比较候选实现并投票。"},
        {"role": "user", "content": vote_prompt},
    ]

    workers = max(1, min(max_workers, len(small_clients)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        vote_futures = [
            pool.submit(client.chat, vote_messages, stage="vote") for client in small_clients
        ]
        vote_resps = [f.result() for f in vote_futures]

    votes: list[int] = []
    for resp in vote_resps:
        match = _VOTE_RE.search(resp.content)
        idx = int(match.group(1)) if match else 0
        votes.append(idx if 0 <= idx < len(candidates) else 0)

    tally = Counter(votes)
    winner_idx = sorted(tally.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

    all_resps = list(draft_resps) + vote_resps
    return PipelineOutput(
        pipeline="multi_small_vote",
        final_code=candidates[winner_idx],
        usage=summarize_usage(all_resps),
        trace={
            "workers": [c.config.name for c in small_clients],
            "from_cache": cached_drafts is not None,
            "candidates": candidates,
            "votes": votes,
            "winner_idx": winner_idx,
        },
    )


def _run_public_precheck(
    candidates: list[str],
    small_clients: list[LLMClient],
    task: dict[str, Any],
    test_timeout_sec: float,
) -> list[dict[str, Any]]:
    public_tests = task.get("public_tests", "")
    setup_code = task.get("setup_code", "")
    records: list[dict[str, Any]] = []
    for idx, code in enumerate(candidates):
        check = run_unit_test(
            code,
            public_tests,
            timeout_sec=test_timeout_sec,
            setup_code=setup_code,
        )
        records.append(
            {
                "idx": idx,
                "worker": small_clients[idx].config.name,
                "public_test_passed": check.passed,
                "error_type": check.error_type,
                "error_message": check.error_message[:200],
            }
        )
    return records


def _parse_judge_output(
    judge_content: str,
    candidates: list[str],
    allowed_indices: list[int],
    entry_point: str,
    fallback_idx: int,
) -> tuple[str, str, str]:
    select_match = _SELECT_RE.search(judge_content)
    if select_match:
        parsed_idx = int(select_match.group(1))
        if parsed_idx in allowed_indices and 0 <= parsed_idx < len(candidates):
            return candidates[parsed_idx], f"SELECT {parsed_idx}", "SELECT"

    patched = extract_python_code(judge_content, entry_point)
    if not entry_point or f"def {entry_point}" in patched:
        return patched, "PATCH", "PATCH"

    return candidates[fallback_idx], f"FALLBACK {fallback_idx}", "FALLBACK"


def run_hetero_judge(
    task: dict[str, Any],
    small_clients: list[LLMClient],
    frontier_client: LLMClient,
    max_workers: int = 3,
    test_timeout_sec: float = 5.0,
    cached_drafts: tuple[list[str], list[LLMResponse]] | None = None,
) -> PipelineOutput:
    """路线 3（基础版）：小模型并行草稿 + 公开样例预检 + 无条件全量草稿送前沿模型裁判。"""
    if cached_drafts is not None:
        candidates, draft_resps = cached_drafts
    else:
        candidates, draft_resps = generate_small_drafts(
            small_clients, task, max_workers=max_workers
        )

    precheck_records = _run_public_precheck(candidates, small_clients, task, test_timeout_sec)
    candidate_blocks: list[str] = []
    for rec in precheck_records:
        idx = rec["idx"]
        status = (
            "PASS"
            if rec["public_test_passed"]
            else f"FAIL ({rec['error_type']}: {rec['error_message']})"
        )
        candidate_blocks.append(
            f"[Candidate {idx} | 公开样例预检: {status}]\n```python\n{candidates[idx]}\n```"
        )

    judge_user_prompt = (
        f"题目说明：\n{task['prompt']}\n\n"
        "小模型候选草稿及公开样例预检结果：\n"
        + "\n\n".join(candidate_blocks)
        + "\n\n请按以下步骤完成裁判收口：\n"
        "1. 简要拆解本题的核心约束、时间复杂度与易错边界条件（如空输入、零值、负数截断、无序输入等）；\n"
        "2. 若已有候选同时通过公开样例且完整覆盖所有边界条件，请在最后一行输出 `DECISION: SELECT <编号>`，不要重复输出代码；\n"
        "3. 仅当所有候选均存在错误或遗漏边界时，输出 `DECISION: PATCH`，并在单个 ```python 代码块中给出最小修正后的完整实现。"
    )
    judge_messages = [
        {
            "role": "system",
            "content": "你担任异构多智能体编程框架的总控与裁判，负责审查边界条件并以最小输出开销收口最终代码。",
        },
        {"role": "user", "content": judge_user_prompt},
    ]

    judge_resp = frontier_client.chat(judge_messages, stage="judge")
    passing = [r["idx"] for r in precheck_records if r["public_test_passed"]]
    fallback_idx = passing[0] if passing else 0
    final_code, decision, decision_type = _parse_judge_output(
        judge_content=judge_resp.content,
        candidates=candidates,
        allowed_indices=list(range(len(candidates))),
        entry_point=task.get("entry_point", ""),
        fallback_idx=fallback_idx,
    )

    all_resps = list(draft_resps) + [judge_resp]
    return PipelineOutput(
        pipeline="hetero_judge",
        final_code=final_code,
        usage=summarize_usage(all_resps),
        trace={
            "workers": [c.config.name for c in small_clients],
            "from_cache": cached_drafts is not None,
            "candidates": candidates,
            "precheck": [
                {k: v for k, v in r.items() if k != "error_message"} for r in precheck_records
            ],
            "judge_model": frontier_client.config.name,
            "judge_decision": decision,
            "judge_decision_type": decision_type,
            "num_sent_to_judge": len(candidates),
        },
    )


def run_hetero_gated(
    task: dict[str, Any],
    small_clients: list[LLMClient],
    frontier_client: LLMClient,
    max_workers: int = 3,
    test_timeout_sec: float = 5.0,
    fast_exit_on_all_pass: bool = False,
    cached_drafts: tuple[list[str], list[LLMResponse]] | None = None,
) -> PipelineOutput:
    """路线 3b（门控剪枝消融版）：公开单测剪枝去重 + 全败直转前沿直解 + 可选置信早退。

    针对基础版 `hetero_judge` 将全部草稿无条件送入裁判造成的 Input Token 膨胀与错误草稿锚定噪声：
    1. 仅保留通过公开样例的去重候选送审，直接剪除已失败和重复草稿；
    2. 当全部候选均未通过公开样例时，不再拼接长篇错误代码，改为轻量提示常见错因并直转前沿直解；
    3. 当 `fast_exit_on_all_pass=True` 且题面含实质公开断言、全部小模型通过且出现去重一致实现时，跳过前沿调用。
    """
    if cached_drafts is not None:
        candidates, draft_resps = cached_drafts
    else:
        candidates, draft_resps = generate_small_drafts(
            small_clients, task, max_workers=max_workers
        )

    precheck_records = _run_public_precheck(candidates, small_clients, task, test_timeout_sec)
    passing_indices = [r["idx"] for r in precheck_records if r["public_test_passed"]]

    # 按规范化文本对通过公开样例的候选去重，记录支持计数
    unique_passing: list[int] = []
    norm_to_rep: dict[str, int] = {}
    support_counts: Counter[int] = Counter()
    for idx in passing_indices:
        key = _normalize_code_key(candidates[idx])
        if key not in norm_to_rep:
            norm_to_rep[key] = idx
            unique_passing.append(idx)
        rep = norm_to_rep[key]
        support_counts[rep] += 1

    # Gate 1: 可选置信早退（仅在具备真实输入输出公开断言、全部通过且存在多数一致代码时触发）
    has_substantive_pub = _has_substantive_public_tests(task.get("public_tests", ""))
    if (
        fast_exit_on_all_pass
        and has_substantive_pub
        and len(passing_indices) == len(candidates)
        and support_counts
    ):
        top_idx, top_cnt = support_counts.most_common(1)[0]
        if top_cnt >= 2:
            return PipelineOutput(
                pipeline="hetero_gated",
                final_code=candidates[top_idx],
                usage=summarize_usage(list(draft_resps)),
                trace={
                    "workers": [c.config.name for c in small_clients],
                    "from_cache": cached_drafts is not None,
                    "candidates": candidates,
                    "precheck": [
                        {k: v for k, v in r.items() if k != "error_message"}
                        for r in precheck_records
                    ],
                    "judge_model": frontier_client.config.name,
                    "judge_decision": f"FAST_ACCEPT {top_idx}",
                    "judge_decision_type": "FAST_ACCEPT",
                    "num_sent_to_judge": 0,
                },
            )

    # Gate 2: 全部小模型均未通过公开样例 -> 跳过错误草稿上下文，直接由前沿模型干净求解
    if not unique_passing:
        err_summary = ", ".join(
            sorted({r["error_type"] or "Error" for r in precheck_records})
        )
        direct_messages = [
            {"role": "system", "content": _DRAFT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"{task['prompt']}\n\n"
                    f"（补充提示：小模型草稿在公开样例上均失败，主要报错类型：{err_summary}，请独立严谨作答。）"
                ),
            },
        ]
        frontier_resp = frontier_client.chat(direct_messages, stage="generate")
        final_code = extract_python_code(frontier_resp.content, task.get("entry_point", ""))
        return PipelineOutput(
            pipeline="hetero_gated",
            final_code=final_code,
            usage=summarize_usage(list(draft_resps) + [frontier_resp]),
            trace={
                "workers": [c.config.name for c in small_clients],
                "from_cache": cached_drafts is not None,
                "candidates": candidates,
                "precheck": [
                    {k: v for k, v in r.items() if k != "error_message"}
                    for r in precheck_records
                ],
                "judge_model": frontier_client.config.name,
                "judge_decision": "ESCALATE_DIRECT",
                "judge_decision_type": "ESCALATE_DIRECT",
                "num_sent_to_judge": 0,
            },
        )

    # Gate 3: 仅将通过公开样例的去重候选送入前沿裁判（大幅压缩 Input Token）
    candidate_blocks = [
        f"[Candidate {idx} | 公开样例预检: PASS | 一致票数: {support_counts[idx]}]\n"
        f"```python\n{candidates[idx]}\n```"
        for idx in unique_passing
    ]
    judge_user_prompt = (
        f"题目说明：\n{task['prompt']}\n\n"
        f"以下 {len(unique_passing)} 份去重候选已通过公开样例预检（共 {len(candidates)} 份原始草稿）：\n"
        + "\n\n".join(candidate_blocks)
        + "\n\n请检查潜在边界条件与时间复杂度：\n"
        "1. 若已有候选完全正确，请在最后一行输出 `DECISION: SELECT <编号>`，不要重复输出代码；\n"
        "2. 仅当所有候选均遗漏边界或超时风险时，输出 `DECISION: PATCH` 并在单个 ```python 代码块中给出修正实现。"
    )
    judge_messages = [
        {
            "role": "system",
            "content": "你担任异构多智能体编程框架的门控裁判，请聚焦边界审查并以最小输出开销收口最终代码。",
        },
        {"role": "user", "content": judge_user_prompt},
    ]

    judge_resp = frontier_client.chat(judge_messages, stage="judge")
    final_code, decision, decision_type = _parse_judge_output(
        judge_content=judge_resp.content,
        candidates=candidates,
        allowed_indices=unique_passing,
        entry_point=task.get("entry_point", ""),
        fallback_idx=unique_passing[0],
    )

    return PipelineOutput(
        pipeline="hetero_gated",
        final_code=final_code,
        usage=summarize_usage(list(draft_resps) + [judge_resp]),
        trace={
            "workers": [c.config.name for c in small_clients],
            "from_cache": cached_drafts is not None,
            "candidates": candidates,
            "precheck": [
                {k: v for k, v in r.items() if k != "error_message"} for r in precheck_records
            ],
            "judge_model": frontier_client.config.name,
            "judge_decision": decision,
            "judge_decision_type": decision_type,
            "num_sent_to_judge": len(unique_passing),
        },
    )
