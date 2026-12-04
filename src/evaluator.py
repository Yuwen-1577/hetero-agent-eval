from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
import tempfile
import time

_PRELUDE = (
    "from __future__ import annotations\n"
    "import bisect, collections, copy, functools, heapq, itertools, json, math, re, string, sys\n"
    "from collections import Counter, defaultdict, deque\n"
    "from functools import cache, lru_cache\n"
    "from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple\n"
    "sys.setrecursionlimit(20000)\n\n"
)


@dataclass(frozen=True)
class EvalResult:
    passed: bool
    pass_at_1: float
    error_type: str | None
    error_message: str
    elapsed_ms: float


def run_unit_test(
    candidate_code: str,
    test_code: str,
    timeout_sec: float = 5.0,
    setup_code: str = "",
) -> EvalResult:
    """在隔离子进程中执行候选代码与断言测试，带超时控制。"""
    if not candidate_code.strip():
        return EvalResult(
            passed=False,
            pass_at_1=0.0,
            error_type="EmptyCodeError",
            error_message="Model returned empty code.",
            elapsed_ms=0.0,
        )

    setup_block = f"{setup_code.rstrip()}\n\n" if setup_code.strip() else ""
    script_content = (
        f"{_PRELUDE}{setup_block}{candidate_code}\n\n# --- Unit Tests ---\n{test_code}\n"
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        script_path = Path(tmpdir) / "eval_target.py"
        script_path.write_text(script_content, encoding="utf-8")

        start = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            return EvalResult(
                passed=False,
                pass_at_1=0.0,
                error_type="TimeoutError",
                error_message=f"Execution exceeded timeout ({timeout_sec}s).",
                elapsed_ms=elapsed_ms,
            )

        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        if proc.returncode == 0:
            return EvalResult(
                passed=True,
                pass_at_1=1.0,
                error_type=None,
                error_message="",
                elapsed_ms=elapsed_ms,
            )

        stderr = (proc.stderr or proc.stdout or "").strip()
        lines = [line.strip() for line in stderr.splitlines() if line.strip()]
        last_line = lines[-1] if lines else "Execution failed with non-zero exit code."
        error_type = last_line.split(":", 1)[0].strip() if ":" in last_line else last_line

        return EvalResult(
            passed=False,
            pass_at_1=0.0,
            error_type=error_type[:64],
            error_message=stderr[-600:],
            elapsed_ms=elapsed_ms,
        )


def compute_pass_at_1(results: list[EvalResult]) -> float:
    if not results:
        return 0.0
    return round(sum(r.pass_at_1 for r in results) / len(results), 4)
