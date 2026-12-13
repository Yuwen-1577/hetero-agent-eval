from __future__ import annotations

from dataclasses import asdict, dataclass
import random
import re
import time
from typing import Any

_STARTER_BLOCK_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ModelConfig:
    name: str
    model: str
    role: str  # "small" | "frontier"
    base_url: str
    api_key: str
    temperature: float = 0.2
    max_tokens: int = 1536
    input_price_per_1m: float = 0.0   # USD per 1M prompt tokens (optional)
    output_price_per_1m: float = 0.0  # USD per 1M completion tokens (optional)


@dataclass(frozen=True)
class LLMResponse:
    content: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    model_name: str
    role: str
    cost_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LLMResponse:
        return cls(
            content=str(data["content"]),
            prompt_tokens=int(data["prompt_tokens"]),
            completion_tokens=int(data["completion_tokens"]),
            total_tokens=int(data["total_tokens"]),
            model_name=str(data["model_name"]),
            role=str(data["role"]),
            cost_usd=float(data.get("cost_usd", 0.0)),
        )


def compute_call_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    config: ModelConfig,
) -> float:
    cost = (
        (prompt_tokens / 1_000_000.0) * config.input_price_per_1m
        + (completion_tokens / 1_000_000.0) * config.output_price_per_1m
    )
    return round(cost, 8)


def summarize_usage(responses: list[LLMResponse]) -> dict[str, int | float]:
    """按模型角色（小模型 vs 前沿模型）汇总精确 Token 消耗与估算费用。"""
    small_prompt = sum(r.prompt_tokens for r in responses if r.role == "small")
    small_completion = sum(r.completion_tokens for r in responses if r.role == "small")
    frontier_prompt = sum(r.prompt_tokens for r in responses if r.role == "frontier")
    frontier_completion = sum(r.completion_tokens for r in responses if r.role == "frontier")

    small_total = small_prompt + small_completion
    frontier_total = frontier_prompt + frontier_completion
    total = small_total + frontier_total
    frontier_ratio = round(frontier_total / total, 4) if total > 0 else 0.0

    small_cost = sum(r.cost_usd for r in responses if r.role == "small")
    frontier_cost = sum(r.cost_usd for r in responses if r.role == "frontier")
    total_cost = small_cost + frontier_cost

    return {
        "num_calls": len(responses),
        "small_prompt_tokens": small_prompt,
        "small_completion_tokens": small_completion,
        "small_total_tokens": small_total,
        "frontier_prompt_tokens": frontier_prompt,
        "frontier_completion_tokens": frontier_completion,
        "frontier_total_tokens": frontier_total,
        "total_tokens": total,
        "frontier_token_ratio": frontier_ratio,
        "small_cost_usd": round(small_cost, 6),
        "frontier_cost_usd": round(frontier_cost, 6),
        "total_cost_usd": round(total_cost, 6),
    }


def _is_retryable_error(exc: Exception) -> bool:
    name = type(exc).__name__
    if name in {
        "RateLimitError",
        "APITimeoutError",
        "APIConnectionError",
        "InternalServerError",
        "TimeoutError",
        "ConnectionError",
    }:
        return True
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and (status_code == 429 or status_code >= 500):
        return True
    return False


class LLMClient:
    """极简 OpenAI 兼容客户端，支持云端 API / 本地 Ollama、指数退避重试与离线 Mock 测试。"""

    def __init__(
        self,
        config: ModelConfig,
        mock: bool = False,
        timeout_sec: float = 120.0,
        max_retries: int = 3,
        retry_backoff_sec: float = 2.0,
    ) -> None:
        self.config = config
        self.mock = mock
        self.max_retries = max(0, max_retries)
        self.retry_backoff_sec = max(0.5, retry_backoff_sec)
        self._client: Any = None

        if not self.mock:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError(
                    "未安装 openai 依赖，请先执行: pip install -r requirements.txt"
                ) from exc
            if not self.config.api_key:
                raise ValueError(
                    f"模型 '{self.config.name}' 未配置 API Key，请检查环境变量或 .env 文件。"
                )
            self._client = OpenAI(
                base_url=self.config.base_url,
                api_key=self.config.api_key,
                timeout=timeout_sec,
                max_retries=0,
            )

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        stage: str = "generate",
    ) -> LLMResponse:
        if self.mock:
            return self._mock_chat(messages, stage=stage)

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.chat.completions.create(
                    model=self.config.model,
                    messages=messages,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                )
                content = resp.choices[0].message.content or ""
                usage = resp.usage
                prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
                total_tokens = int(
                    getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens)
                )
                return LLMResponse(
                    content=content,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    model_name=self.config.name,
                    role=self.config.role,
                    cost_usd=compute_call_cost_usd(
                        prompt_tokens, completion_tokens, self.config
                    ),
                )
            except Exception as exc:
                last_exc = exc
                if attempt >= self.max_retries or not _is_retryable_error(exc):
                    raise
                delay = self.retry_backoff_sec * (2**attempt) + random.uniform(0.0, 0.5)
                print(
                    f"  [retry {attempt + 1}/{self.max_retries}] {self.config.name} "
                    f"encountered {type(exc).__name__}, sleeping {delay:.1f}s..."
                )
                time.sleep(delay)

        assert last_exc is not None
        raise last_exc

    def _mock_chat(
        self,
        messages: list[dict[str, str]],
        *,
        stage: str,
    ) -> LLMResponse:
        """离线确定性桩响应：用于验证流水线调度、投票解析、裁判收口、缓存与单测执行。"""
        joined = "\n".join(m.get("content", "") for m in messages)

        if stage == "vote":
            content = "候选 0 结构简洁，示例输入推导一致。\nVOTE: 0"
        elif stage == "judge":
            content = self._mock_judge_response(joined)
        else:
            content = self._mock_draft_response(joined)

        prompt_tokens = max(16, len(joined) // 3)
        completion_tokens = max(8, len(content) // 3)
        return LLMResponse(
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            model_name=self.config.name,
            role=self.config.role,
            cost_usd=compute_call_cost_usd(prompt_tokens, completion_tokens, self.config),
        )

    def _mock_draft_response(self, prompt_text: str) -> str:
        is_first_worker = "qwen" in self.config.name.lower()
        is_frontier = self.config.role == "frontier"

        if "def merge_intervals" in prompt_text:
            return (
                "```python\n"
                "def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n"
                "    if not intervals:\n"
                "        return []\n"
                "    ordered = sorted(intervals, key=lambda x: x[0])\n"
                "    merged = [ordered[0][:]]\n"
                "    for start, end in ordered[1:]:\n"
                "        if start <= merged[-1][1]:\n"
                "            merged[-1][1] = max(merged[-1][1], end)\n"
                "        else:\n"
                "            merged.append([start, end])\n"
                "    return merged\n"
                "```"
            )

        if "def longest_k_distinct" in prompt_text:
            if is_first_worker and not is_frontier:
                return (
                    "```python\n"
                    "def longest_k_distinct(s: str, k: int) -> int:\n"
                    "    counts: dict[str, int] = {}\n"
                    "    left = 0\n"
                    "    best = 1\n"
                    "    for right, ch in enumerate(s):\n"
                    "        counts[ch] = counts.get(ch, 0) + 1\n"
                    "        while len(counts) > k:\n"
                    "            left_ch = s[left]\n"
                    "            counts[left_ch] -= 1\n"
                    "            if counts[left_ch] == 0:\n"
                    "                del counts[left_ch]\n"
                    "            left += 1\n"
                    "        best = max(best, right - left + 1)\n"
                    "    return best\n"
                    "```"
                )
            return (
                "```python\n"
                "def longest_k_distinct(s: str, k: int) -> int:\n"
                "    if k <= 0 or not s:\n"
                "        return 0\n"
                "    counts: dict[str, int] = {}\n"
                "    left = 0\n"
                "    best = 0\n"
                "    for right, ch in enumerate(s):\n"
                "        counts[ch] = counts.get(ch, 0) + 1\n"
                "        while len(counts) > k:\n"
                "            left_ch = s[left]\n"
                "            counts[left_ch] -= 1\n"
                "            if counts[left_ch] == 0:\n"
                "                del counts[left_ch]\n"
                "            left += 1\n"
                "        best = max(best, right - left + 1)\n"
                "    return best\n"
                "```"
            )

        if "def eval_rpn" in prompt_text:
            div_expr = "int(a / b)" if is_frontier else "a // b"
            return (
                "```python\n"
                "def eval_rpn(tokens: list[str]) -> int:\n"
                "    stack: list[int] = []\n"
                "    for tok in tokens:\n"
                "        if tok in {'+', '-', '*', '/'}:\n"
                "            b, a = stack.pop(), stack.pop()\n"
                "            if tok == '+':\n"
                "                stack.append(a + b)\n"
                "            elif tok == '-':\n"
                "                stack.append(a - b)\n"
                "            elif tok == '*':\n"
                "                stack.append(a * b)\n"
                "            else:\n"
                f"                stack.append({div_expr})\n"
                "        else:\n"
                "            stack.append(int(tok))\n"
                "    return stack[0]\n"
                "```"
            )

        starter_blocks = _STARTER_BLOCK_RE.findall(prompt_text)
        if starter_blocks and "class Solution:" in starter_blocks[-1]:
            starter = starter_blocks[-1].rstrip()
            return f"```python\n{starter}\n        return None\n```"

        user_only = prompt_text.split("请保持原函数签名", 1)[-1]
        def_idx = user_only.find("def ")
        if def_idx != -1:
            return f"```python\n{user_only[def_idx:].rstrip()}\n    return None\n```"
        return f"```python\n{prompt_text.rstrip()}\n    return None\n```"

    def _mock_judge_response(self, judge_prompt: str) -> str:
        if "def merge_intervals" in judge_prompt:
            return (
                "边界检查：需处理空列表、未排序输入与包含区间。候选 0 已覆盖。\n"
                "DECISION: SELECT 0"
            )
        if "def longest_k_distinct" in judge_prompt:
            # 若经过去重/剪枝后，查找包含 `if k <= 0` 的候选编号
            for match in re.finditer(r"\[Candidate (\d+)[^\]]*\]\n```python\n(.*?)```", judge_prompt, re.DOTALL):
                if "k <= 0" in match.group(2):
                    return (
                        f"边界检查：候选 {match.group(1)} 正确处理空串与 k=0 边界。\n"
                        f"DECISION: SELECT {match.group(1)}"
                    )
            return "DECISION: SELECT 1"
        if "def eval_rpn" in judge_prompt:
            return (
                "边界检查：候选均使用 `a // b`，在负数除法时向下取整而非向零截断，需修正为 `int(a / b)`。\n"
                "DECISION: PATCH\n"
                "```python\n"
                "def eval_rpn(tokens: list[str]) -> int:\n"
                "    stack: list[int] = []\n"
                "    for tok in tokens:\n"
                "        if tok in {'+', '-', '*', '/'}:\n"
                "            b, a = stack.pop(), stack.pop()\n"
                "            if tok == '+':\n"
                "                stack.append(a + b)\n"
                "            elif tok == '-':\n"
                "                stack.append(a - b)\n"
                "            elif tok == '*':\n"
                "                stack.append(a * b)\n"
                "            else:\n"
                "                stack.append(int(a / b))\n"
                "        else:\n"
                "            stack.append(int(tok))\n"
                "    return stack[0]\n"
                "```"
            )
        # 默认选提示词中列出的第一个候选编号
        first = re.search(r"\[Candidate (\d+)", judge_prompt)
        idx = first.group(1) if first else "0"
        return f"DECISION: SELECT {idx}"
