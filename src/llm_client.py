from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    name: str
    model: str
    role: str  # "small" | "frontier"
    base_url: str
    api_key: str
    temperature: float = 0.2
    max_tokens: int = 1024


@dataclass(frozen=True)
class LLMResponse:
    content: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    model_name: str
    role: str


def summarize_usage(responses: list[LLMResponse]) -> dict[str, int | float]:
    """按模型角色（本地小模型 vs 前沿模型）汇总精确 Token 消耗。"""
    small_prompt = sum(r.prompt_tokens for r in responses if r.role == "small")
    small_completion = sum(r.completion_tokens for r in responses if r.role == "small")
    frontier_prompt = sum(r.prompt_tokens for r in responses if r.role == "frontier")
    frontier_completion = sum(r.completion_tokens for r in responses if r.role == "frontier")

    small_total = small_prompt + small_completion
    frontier_total = frontier_prompt + frontier_completion
    total = small_total + frontier_total
    frontier_ratio = round(frontier_total / total, 4) if total > 0 else 0.0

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
    }


class LLMClient:
    """极简 OpenAI 兼容客户端，统一对接本地 Ollama 与云端 API，支持离线 Mock 测试。"""

    def __init__(self, config: ModelConfig, mock: bool = False) -> None:
        self.config = config
        self.mock = mock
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
            )

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        stage: str = "generate",
    ) -> LLMResponse:
        if self.mock:
            return self._mock_chat(messages, stage=stage)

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
        )

    def _mock_chat(
        self,
        messages: list[dict[str, str]],
        *,
        stage: str,
    ) -> LLMResponse:
        """离线确定性桩响应：用于验证流水线调度、投票解析、裁判收口与子进程单测执行。"""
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
        )

    def _mock_draft_response(self, prompt_text: str) -> str:
        is_first_worker = "qwen" in self.config.name.lower()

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
            if is_first_worker:
                # 模拟小模型遗漏 k == 0 / 空串边界但能通过公开样例的情况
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
            # 模拟多个小模型集体将向零截断误写为 Python 向下取整 // 的典型跑偏现象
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
                "                stack.append(a // b)\n"
                "        else:\n"
                "            stack.append(int(tok))\n"
                "    return stack[0]\n"
                "```"
            )

        # 任意自定义题目的兜底桩代码
        return f"```python\n{prompt_text.rstrip()}\n    return None\n```"

    def _mock_judge_response(self, judge_prompt: str) -> str:
        if "def merge_intervals" in judge_prompt:
            return (
                "边界检查：需处理空列表、未排序输入与包含区间。候选 0 已覆盖。\n"
                "DECISION: SELECT 0"
            )
        if "def longest_k_distinct" in judge_prompt:
            return (
                "边界检查：候选 0 将 best 初始化为 1，在空串与 k=0 时错误；候选 1 边界完整。\n"
                "DECISION: SELECT 1"
            )
        if "def eval_rpn" in judge_prompt:
            return (
                "边界检查：所有候选均使用 `a // b`，在负数除法时向下取整而非向零截断，需修正为 `int(a / b)`。\n"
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
        return "DECISION: SELECT 0"
