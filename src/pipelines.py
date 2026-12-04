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
            # 优先匹配包含目标函数定义的代码块（取最后一个，避免匹配题面示例块）
            matching = [b for b in blocks if f"def {entry_point}" in b]
            if matching:
                return matching[-1]
        return blocks[-1]
    return raw_text.strip()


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
    """上界参照路线：单个前沿模型直出，用于对比 Pass@1 逼近度与绝对 Token 节省率。"""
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
    # 票数相同时按较小候选编号确定性打破平局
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


def run_hetero_judge(
    task: dict[str, Any],
    small_clients: list[LLMClient],
    frontier_client: LLMClient,
    max_workers: int = 3,
    test_timeout_sec: float = 5.0,
    cached_drafts: tuple[list[str], list[LLMResponse]] | None = None,
) -> PipelineOutput:
    """路线 3：小模型并行草稿 + 公开样例客观预检 + 前沿模型拆解边界与裁判收口。"""
    if cached_drafts is not None:
        candidates, draft_resps = cached_drafts
    else:
        candidates, draft_resps = generate_small_drafts(
            small_clients, task, max_workers=max_workers
        )

    # 仅执行题目自带的公开示例断言（或纯函数存在性冒烟检查），严禁接触评测集隐藏 test_code
    public_tests = task.get("public_tests", "")
    setup_code = task.get("setup_code", "")
    precheck_records: list[dict[str, Any]] = []
    candidate_blocks: list[str] = []

    for idx, code in enumerate(candidates):
        check = run_unit_test(
            code,
            public_tests,
            timeout_sec=test_timeout_sec,
            setup_code=setup_code,
        )
        status = "PASS" if check.passed else f"FAIL ({check.error_type}: {check.error_message})"
        precheck_records.append(
            {
                "idx": idx,
                "worker": small_clients[idx].config.name,
                "public_test_passed": check.passed,
                "error_type": check.error_type,
            }
        )
        candidate_blocks.append(
            f"[Candidate {idx} | 公开样例预检: {status}]\n```python\n{code}\n```"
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
    select_match = _SELECT_RE.search(judge_resp.content)

    selected_idx: int | None = None
    if select_match:
        parsed_idx = int(select_match.group(1))
        if 0 <= parsed_idx < len(candidates):
            selected_idx = parsed_idx

    if selected_idx is not None:
        final_code = candidates[selected_idx]
        decision = f"SELECT {selected_idx}"
        decision_type = "SELECT"
    else:
        patched = extract_python_code(judge_resp.content, task.get("entry_point", ""))
        entry_point = task.get("entry_point", "")
        if not entry_point or f"def {entry_point}" in patched:
            final_code = patched
            decision = "PATCH"
            decision_type = "PATCH"
        else:
            # 裁判输出格式异常时，优先回退到通过公开样例的第一个候选
            passing = [r["idx"] for r in precheck_records if r["public_test_passed"]]
            fallback_idx = passing[0] if passing else 0
            final_code = candidates[fallback_idx]
            decision = f"FALLBACK {fallback_idx}"
            decision_type = "FALLBACK"

    all_resps = list(draft_resps) + [judge_resp]
    return PipelineOutput(
        pipeline="hetero_judge",
        final_code=final_code,
        usage=summarize_usage(all_resps),
        trace={
            "workers": [c.config.name for c in small_clients],
            "from_cache": cached_drafts is not None,
            "candidates": candidates,
            "precheck": precheck_records,
            "judge_model": frontier_client.config.name,
            "judge_decision": decision,
            "judge_decision_type": decision_type,
        },
    )
