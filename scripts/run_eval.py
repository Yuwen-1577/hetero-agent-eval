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
from src.llm_client import LLMClient, ModelConfig
from src.pipelines import (
    PipelineOutput,
    run_hetero_judge,
    run_multi_small_vote,
    run_single_small,
)

PIPELINE_CHOICES = ("single_small", "multi_small_vote", "hetero_judge", "all")


def build_model_config(raw: dict[str, Any]) -> ModelConfig:
    base_url = os.getenv(raw.get("base_url_env", ""), "") or raw.get("default_base_url", "")
    api_key = os.getenv(raw.get("api_key_env", ""), "") or raw.get("default_api_key", "")
    return ModelConfig(
        name=str(raw["name"]),
        model=str(raw["model"]),
        role=str(raw.get("role", "small")),
        base_url=str(base_url),
        api_key=str(api_key),
        temperature=float(raw.get("temperature", 0.2)),
        max_tokens=int(raw.get("max_tokens", 1024)),
    )


def load_tasks(dataset_path: Path) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    with dataset_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                tasks.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"数据集 {dataset_path}:{line_no} JSON 解析失败: {exc}") from exc
    if not tasks:
        raise ValueError(f"数据集为空: {dataset_path}")
    return tasks


def resolve_config_path(explicit_config: str | None) -> Path:
    if explicit_config:
        return Path(explicit_config)
    local_cfg = PROJECT_ROOT / "configs" / "models.yaml"
    if local_cfg.exists():
        return local_cfg
    return PROJECT_ROOT / "configs" / "models.example.yaml"


def evaluate_pipeline(
    pipeline_name: str,
    tasks: list[dict[str, Any]],
    cfg: dict[str, Any],
    output_dir: Path,
    mock: bool,
) -> Path:
    runtime_cfg = cfg.get("runtime", {})
    max_workers = int(runtime_cfg.get("max_workers", 3))
    timeout_sec = float(runtime_cfg.get("test_timeout_sec", 5.0))

    small_cfgs = [build_model_config(item) for item in cfg["small_models"]]
    small_clients = [LLMClient(mc, mock=mock) for mc in small_cfgs]

    frontier_client: LLMClient | None = None
    if pipeline_name == "hetero_judge":
        frontier_cfg = build_model_config(cfg["frontier_judge"])
        frontier_client = LLMClient(frontier_cfg, mock=mock)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = "_mock" if mock else ""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"{pipeline_name}_{timestamp}{suffix}.jsonl"

    eval_results: list[EvalResult] = []
    total_small_tokens = 0
    total_frontier_tokens = 0

    mode_tag = "MOCK" if mock else "LIVE"
    print(f"\n=== [{mode_tag}] Pipeline: {pipeline_name} | Tasks: {len(tasks)} ===")

    with out_file.open("w", encoding="utf-8") as writer:
        for task in tasks:
            if pipeline_name == "single_small":
                pipe_out: PipelineOutput = run_single_small(task, small_clients)
            elif pipeline_name == "multi_small_vote":
                pipe_out = run_multi_small_vote(
                    task, small_clients, max_workers=max_workers
                )
            elif pipeline_name == "hetero_judge":
                assert frontier_client is not None
                pipe_out = run_hetero_judge(
                    task,
                    small_clients,
                    frontier_client,
                    max_workers=max_workers,
                    test_timeout_sec=timeout_sec,
                )
            else:
                raise ValueError(f"未知实验路线: {pipeline_name}")

            eval_res = run_unit_test(
                pipe_out.final_code,
                task["test_code"],
                timeout_sec=timeout_sec,
            )
            eval_results.append(eval_res)

            small_tok = int(pipe_out.usage["small_total_tokens"])
            frontier_tok = int(pipe_out.usage["frontier_total_tokens"])
            total_small_tokens += small_tok
            total_frontier_tokens += frontier_tok

            status_str = "PASS" if eval_res.passed else f"FAIL ({eval_res.error_type})"
            print(
                f"  - {task['task_id']:<10} | {status_str:<24} | "
                f"small_tok={small_tok:<5} frontier_tok={frontier_tok:<5} "
                f"({eval_res.elapsed_ms:.1f} ms)"
            )

            record = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "mock": mock,
                "pipeline": pipeline_name,
                "task_id": task["task_id"],
                "entry_point": task.get("entry_point", ""),
                "passed": eval_res.passed,
                "pass_at_1": eval_res.pass_at_1,
                "error_type": eval_res.error_type,
                "error_message": eval_res.error_message,
                "eval_elapsed_ms": eval_res.elapsed_ms,
                "usage": pipe_out.usage,
                "trace": pipe_out.trace,
                "final_code": pipe_out.final_code,
            }
            writer.write(json.dumps(record, ensure_ascii=False) + "\n")

    overall_pass = compute_pass_at_1(eval_results)
    grand_total = total_small_tokens + total_frontier_tokens
    frontier_ratio = round(total_frontier_tokens / grand_total, 4) if grand_total > 0 else 0.0
    passed_cnt = sum(1 for r in eval_results if r.passed)

    print(
        f"Summary [{pipeline_name}]: Pass@1 = {overall_pass:.2%} ({passed_cnt}/{len(tasks)}) | "
        f"Small Tokens = {total_small_tokens} | Frontier Tokens = {total_frontier_tokens} | "
        f"Frontier Ratio = {frontier_ratio:.2%}"
    )
    print(f"Saved JSONL -> {out_file}")
    return out_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="异构多智能体编程评测实验入口（支持本地 Ollama 与云端裁判接口）"
    )
    parser.add_argument(
        "--pipeline",
        choices=PIPELINE_CHOICES,
        default="hetero_judge",
        help="选择实验路线（all 表示依次运行全部 3 组路线）",
    )
    parser.add_argument(
        "--dataset",
        default=str(PROJECT_ROOT / "data" / "sample_tasks.jsonl"),
        help="JSONL 评测集路径",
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
        "--mock",
        action="store_true",
        help="启用离线桩模式，不请求真实模型接口，用于跑通流水线与单测自检",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    args = parse_args()

    config_path = resolve_config_path(args.config)
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    tasks = load_tasks(Path(args.dataset))
    output_dir = Path(args.output_dir)

    target_pipelines = (
        ["single_small", "multi_small_vote", "hetero_judge"]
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
        )


if __name__ == "__main__":
    main()
