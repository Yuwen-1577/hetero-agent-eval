from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluator import EvalResult, compute_pass_at_1, run_unit_test
from src.llm_client import LLMClient, LLMResponse, ModelConfig
from src.pipelines import (
    PipelineOutput,
    generate_small_drafts,
    run_hetero_gated,
    run_hetero_judge,
    run_multi_small_vote,
    run_single_frontier,
    run_single_small,
)

PIPELINE_CHOICES = (
    "single_small",
    "multi_small_vote",
    "hetero_judge",
    "hetero_gated",
    "single_frontier",
    "all",
)

_ENV_FALLBACKS = {
    "SMALL_BASE_URL": "LOCAL_BASE_URL",
    "SMALL_API_KEY": "LOCAL_API_KEY",
}


def build_model_config(raw: dict[str, Any]) -> ModelConfig:
    base_env = raw.get("base_url_env", "")
    key_env = raw.get("api_key_env", "")

    base_url = (
        os.getenv(base_env, "")
        or os.getenv(_ENV_FALLBACKS.get(base_env, ""), "")
        or raw.get("default_base_url", "")
    )
    api_key = (
        os.getenv(key_env, "")
        or os.getenv(_ENV_FALLBACKS.get(key_env, ""), "")
        or raw.get("default_api_key", "")
    )
    return ModelConfig(
        name=str(raw["name"]),
        model=str(raw["model"]),
        role=str(raw.get("role", "small")),
        base_url=str(base_url),
        api_key=str(api_key),
        temperature=float(raw.get("temperature", 0.2)),
        max_tokens=int(raw.get("max_tokens", 1536)),
        input_price_per_1m=float(raw.get("input_price_per_1m", 0.0)),
        output_price_per_1m=float(raw.get("output_price_per_1m", 0.0)),
    )


def load_tasks(
    dataset_path: Path,
    source_filter: str = "all",
    limit: int | None = None,
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    with dataset_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                item = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"数据集 {dataset_path}:{line_no} JSON 解析失败: {exc}") from exc
            if source_filter != "all" and item.get("source") != source_filter:
                continue
            tasks.append(item)
    if limit is not None and limit > 0:
        tasks = tasks[:limit]
    if not tasks:
        raise ValueError(f"筛选后数据集为空: {dataset_path} (source={source_filter})")
    return tasks


def resolve_config_path(explicit_config: str | None) -> Path:
    if explicit_config:
        return Path(explicit_config)
    local_cfg = PROJECT_ROOT / "configs" / "models.yaml"
    if local_cfg.exists():
        return local_cfg
    return PROJECT_ROOT / "configs" / "models.example.yaml"


class DraftCache:
    """持久化小模型候选草稿缓存，支持跨路线公平对照并避免重复调用小模型 API。"""

    def __init__(self, path: Path, worker_names: list[str]) -> None:
        self.path = path
        self.worker_names = worker_names
        self._store: dict[str, tuple[list[str], list[LLMResponse]]] = {}
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as f:
                for line in f:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    row = json.loads(stripped)
                    if row.get("workers") != self.worker_names:
                        continue
                    resps = [LLMResponse.from_dict(r) for r in row["responses"]]
                    self._store[row["task_id"]] = (list(row["candidates"]), resps)

    def get(self, task_id: str) -> tuple[list[str], list[LLMResponse]] | None:
        return self._store.get(task_id)

    def put(
        self,
        task_id: str,
        candidates: list[str],
        responses: list[LLMResponse],
    ) -> None:
        self._store[task_id] = (candidates, responses)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "task_id": task_id,
            "workers": self.worker_names,
            "candidates": candidates,
            "responses": [r.to_dict() for r in responses],
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_existing_records(jsonl_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not jsonl_path.exists():
        return records
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def evaluate_pipeline(
    pipeline_name: str,
    tasks: list[dict[str, Any]],
    cfg: dict[str, Any],
    output_dir: Path,
    mock: bool,
    resume_path: Path | None = None,
    draft_cache: DraftCache | None = None,
    fast_exit_override: bool | None = None,
) -> Path:
    runtime_cfg = cfg.get("runtime", {})
    max_workers = int(runtime_cfg.get("max_workers", 3))
    timeout_sec = float(runtime_cfg.get("test_timeout_sec", 5.0))
    api_timeout_sec = float(runtime_cfg.get("api_timeout_sec", 120.0))
    max_retries = int(runtime_cfg.get("max_retries", 3))
    retry_backoff_sec = float(runtime_cfg.get("retry_backoff_sec", 2.0))
    gated_fast_exit = (
        fast_exit_override
        if fast_exit_override is not None
        else bool(runtime_cfg.get("gated_fast_exit", False))
    )

    uses_small = pipeline_name in {
        "single_small",
        "multi_small_vote",
        "hetero_judge",
        "hetero_gated",
    }
    uses_frontier = pipeline_name in {"hetero_judge", "hetero_gated", "single_frontier"}

    small_clients: list[LLMClient] = []
    if uses_small:
        small_cfgs = [build_model_config(item) for item in cfg["small_models"]]
        small_clients = [
            LLMClient(
                mc,
                mock=mock,
                timeout_sec=api_timeout_sec,
                max_retries=max_retries,
                retry_backoff_sec=retry_backoff_sec,
            )
            for mc in small_cfgs
        ]

    frontier_client: LLMClient | None = None
    if uses_frontier:
        frontier_cfg = build_model_config(cfg["frontier_judge"])
        frontier_client = LLMClient(
            frontier_cfg,
            mock=mock,
            timeout_sec=api_timeout_sec,
            max_retries=max_retries,
            retry_backoff_sec=retry_backoff_sec,
        )

    if resume_path is not None:
        out_file = resume_path
        existing_records = _load_existing_records(out_file)
        done_ids = {r["task_id"] for r in existing_records}
        open_mode = "a"
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = "_mock" if mock else ""
        output_dir.mkdir(parents=True, exist_ok=True)
        out_file = output_dir / f"{pipeline_name}_{timestamp}{suffix}.jsonl"
        existing_records = []
        done_ids = set()
        open_mode = "w"

    eval_results: list[EvalResult] = [
        EvalResult(
            passed=bool(r["passed"]),
            pass_at_1=float(r["pass_at_1"]),
            error_type=r.get("error_type"),
            error_message=str(r.get("error_message", "")),
            elapsed_ms=float(r.get("eval_elapsed_ms", 0.0)),
        )
        for r in existing_records
    ]
    total_small_tokens = sum(int(r["usage"]["small_total_tokens"]) for r in existing_records)
    total_frontier_tokens = sum(
        int(r["usage"]["frontier_total_tokens"]) for r in existing_records
    )
    total_cost_usd = sum(float(r["usage"].get("total_cost_usd", 0.0)) for r in existing_records)

    mode_tag = "MOCK" if mock else "LIVE"
    resume_note = f" | Resumed: {len(done_ids)} done" if done_ids else ""
    print(f"\n=== [{mode_tag}] Pipeline: {pipeline_name} | Tasks: {len(tasks)}{resume_note} ===")

    with out_file.open(open_mode, encoding="utf-8") as writer:
        for idx, task in enumerate(tasks, start=1):
            task_id = task["task_id"]
            if task_id in done_ids:
                continue

            cached_drafts: tuple[list[str], list[LLMResponse]] | None = None
            if draft_cache is not None and uses_small:
                cached_drafts = draft_cache.get(task_id)
                if cached_drafts is None:
                    cached_drafts = generate_small_drafts(
                        small_clients, task, max_workers=max_workers
                    )
                    draft_cache.put(task_id, cached_drafts[0], cached_drafts[1])

            try:
                if pipeline_name == "single_small":
                    pipe_out: PipelineOutput = run_single_small(
                        task, small_clients, cached_drafts=cached_drafts
                    )
                elif pipeline_name == "multi_small_vote":
                    pipe_out = run_multi_small_vote(
                        task,
                        small_clients,
                        max_workers=max_workers,
                        cached_drafts=cached_drafts,
                    )
                elif pipeline_name == "hetero_judge":
                    assert frontier_client is not None
                    pipe_out = run_hetero_judge(
                        task,
                        small_clients,
                        frontier_client,
                        max_workers=max_workers,
                        test_timeout_sec=timeout_sec,
                        cached_drafts=cached_drafts,
                    )
                elif pipeline_name == "hetero_gated":
                    assert frontier_client is not None
                    pipe_out = run_hetero_gated(
                        task,
                        small_clients,
                        frontier_client,
                        max_workers=max_workers,
                        test_timeout_sec=timeout_sec,
                        fast_exit_on_all_pass=gated_fast_exit,
                        cached_drafts=cached_drafts,
                    )
                elif pipeline_name == "single_frontier":
                    assert frontier_client is not None
                    pipe_out = run_single_frontier(task, frontier_client)
                else:
                    raise ValueError(f"未知实验路线: {pipeline_name}")
            except Exception as exc:
                eval_res = EvalResult(
                    passed=False,
                    pass_at_1=0.0,
                    error_type=f"APIError:{type(exc).__name__}",
                    error_message=str(exc)[:600],
                    elapsed_ms=0.0,
                )
                eval_results.append(eval_res)
                record = {
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "mock": mock,
                    "pipeline": pipeline_name,
                    "task_id": task_id,
                    "source": task.get("source", "sample"),
                    "difficulty": task.get("difficulty", "standard"),
                    "entry_point": task.get("entry_point", ""),
                    "passed": False,
                    "pass_at_1": 0.0,
                    "error_type": eval_res.error_type,
                    "error_message": eval_res.error_message,
                    "eval_elapsed_ms": 0.0,
                    "usage": {
                        "num_calls": 0,
                        "small_prompt_tokens": 0,
                        "small_completion_tokens": 0,
                        "small_total_tokens": 0,
                        "frontier_prompt_tokens": 0,
                        "frontier_completion_tokens": 0,
                        "frontier_total_tokens": 0,
                        "total_tokens": 0,
                        "frontier_token_ratio": 0.0,
                        "small_cost_usd": 0.0,
                        "frontier_cost_usd": 0.0,
                        "total_cost_usd": 0.0,
                    },
                    "trace": {},
                    "final_code": "",
                }
                writer.write(json.dumps(record, ensure_ascii=False) + "\n")
                writer.flush()
                print(f"  [{idx:>3}/{len(tasks)}] {task_id:<14} | FAIL ({eval_res.error_type})")
                continue

            setup_code = task.get("setup_code", "")
            eval_res = run_unit_test(
                pipe_out.final_code,
                task["test_code"],
                timeout_sec=timeout_sec,
                setup_code=setup_code,
            )
            eval_results.append(eval_res)

            # 事后离线评估每个小模型候选（仅用于分析 Oracle Pass@K 与附和失误率，推理阶段严格不可见）
            trace = dict(pipe_out.trace)
            candidates = trace.pop("candidates", None)
            oracle_passed: bool | None = None
            if isinstance(candidates, list) and candidates:
                candidate_pass_flags = [
                    run_unit_test(
                        c, task["test_code"], timeout_sec=timeout_sec, setup_code=setup_code
                    ).passed
                    for c in candidates
                ]
                oracle_passed = any(candidate_pass_flags)
                trace["candidate_pass_flags"] = candidate_pass_flags
                trace["oracle_passed"] = oracle_passed

            small_tok = int(pipe_out.usage["small_total_tokens"])
            frontier_tok = int(pipe_out.usage["frontier_total_tokens"])
            task_cost = float(pipe_out.usage.get("total_cost_usd", 0.0))
            total_small_tokens += small_tok
            total_frontier_tokens += frontier_tok
            total_cost_usd += task_cost

            status_str = "PASS" if eval_res.passed else f"FAIL ({eval_res.error_type})"
            extra = ""
            if oracle_passed is not None:
                extra = f" | oracle={'Y' if oracle_passed else 'N'}"
            if "judge_decision" in trace:
                extra += f" | {trace['judge_decision']}"
            print(
                f"  [{idx:>3}/{len(tasks)}] {task_id:<14} | {status_str:<24} | "
                f"small={small_tok:<5} frontier={frontier_tok:<5}{extra}"
            )

            record = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "mock": mock,
                "pipeline": pipeline_name,
                "task_id": task_id,
                "source": task.get("source", "sample"),
                "difficulty": task.get("difficulty", "standard"),
                "entry_point": task.get("entry_point", ""),
                "passed": eval_res.passed,
                "pass_at_1": eval_res.pass_at_1,
                "error_type": eval_res.error_type,
                "error_message": eval_res.error_message,
                "eval_elapsed_ms": eval_res.elapsed_ms,
                "usage": pipe_out.usage,
                "trace": trace,
                "final_code": pipe_out.final_code,
            }
            writer.write(json.dumps(record, ensure_ascii=False) + "\n")
            writer.flush()

    overall_pass = compute_pass_at_1(eval_results)
    grand_total = total_small_tokens + total_frontier_tokens
    frontier_ratio = round(total_frontier_tokens / grand_total, 4) if grand_total > 0 else 0.0
    passed_cnt = sum(1 for r in eval_results if r.passed)

    cost_note = f" | Est. Cost = ${total_cost_usd:.4f}" if total_cost_usd > 0 else ""
    print(
        f"Summary [{pipeline_name}]: Pass@1 = {overall_pass:.2%} ({passed_cnt}/{len(eval_results)}) | "
        f"Small Tokens = {total_small_tokens} | Frontier Tokens = {total_frontier_tokens} | "
        f"Frontier Ratio = {frontier_ratio:.2%}{cost_note}"
    )
    print(f"Saved JSONL -> {out_file}")
    return out_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="异构多智能体编程评测实验入口（支持云端 OpenAI 兼容 API 与本地 Ollama）"
    )
    parser.add_argument(
        "--pipeline",
        choices=PIPELINE_CHOICES,
        default="hetero_judge",
        help="选择实验路线（all 表示依次运行全部 5 组路线）",
    )
    parser.add_argument(
        "--dataset",
        default=str(PROJECT_ROOT / "data" / "sample_tasks.jsonl"),
        help="JSONL 评测集路径（正式实验推荐 data/benchmark_200.jsonl）",
    )
    parser.add_argument(
        "--source",
        choices=("all", "humaneval", "livecodebench_v6"),
        default="all",
        help="按数据来源过滤题目子集",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="仅评测前 N 道题（便于正式全量跑测前做小样本验证）",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="模型配置 YAML 路径（默认优先读取 configs/models.yaml，否则回退至 models.example.yaml）",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "results"),
        help="评测结果输出目录",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="断点续跑已有结果 JSONL 文件（仅限单路线运行时使用）",
    )
    parser.add_argument(
        "--draft-cache",
        default=None,
        help="小模型候选草稿缓存 JSONL 路径（跨路线复用同一批候选草稿，保证对照公平并节省费用）",
    )
    parser.add_argument(
        "--fast-exit",
        action="store_true",
        help="对 hetero_gated 路线开启置信早退门控（覆盖 YAML 中的 gated_fast_exit）",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="启用离线桩模式，不请求真实模型接口，用于跑通流水线与单测自检",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    args = parse_args()

    if args.resume and args.pipeline == "all":
        raise ValueError("--resume 仅支持指定单个 --pipeline 路线。")

    config_path = resolve_config_path(args.config)
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    tasks = load_tasks(Path(args.dataset), source_filter=args.source, limit=args.limit)
    output_dir = Path(args.output_dir)

    draft_cache: DraftCache | None = None
    if args.draft_cache:
        worker_names = [str(item["name"]) for item in cfg["small_models"]]
        draft_cache = DraftCache(Path(args.draft_cache), worker_names=worker_names)

    target_pipelines = (
        [
            "single_small",
            "multi_small_vote",
            "hetero_judge",
            "hetero_gated",
            "single_frontier",
        ]
        if args.pipeline == "all"
        else [args.pipeline]
    )

    for pipe in target_pipelines:
        evaluate_pipeline(
            pipeline_name=pipe,
            tasks=tasks,
            cfg=cfg,
            output_dir=output_dir,
            mock=args.mock,
            resume_path=Path(args.resume) if args.resume else None,
            draft_cache=draft_cache,
            fast_exit_override=True if args.fast_exit else None,
        )


if __name__ == "__main__":
    main()
