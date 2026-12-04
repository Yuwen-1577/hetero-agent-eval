# hetero-agent-eval (WIP)

> 状态：WIP / 基准集与框架就绪（计算机本科大二个人在研实验仓库，已完成 200 题标准评测集构建与离线联调，正式云端模型跑测待启动）。

## 1. 项目简介

在前期尝试用多个 7B/8B 小模型做代码生成与交叉投票时，经常遇到候选解法同质化、面对负数截断或空输入等边界条件时互相附和跑偏的现象，单纯增加投票轮次很难提高正确率。本实验用于验证一种异构协作方案：由多个小模型并行生成候选草稿，先通过题目公开样例做客观执行预检，再交由单个前沿模型拆解边界条件并担任裁判收口。核心目标是检验该方案能否在压低前沿模型 Token 消耗（尤其是输出端生成开销）的前提下，在编程与算法题上逼近单前沿模型直出的通过率。

## 2. 实验设计与指标

评测集 [benchmark_200.jsonl](data/benchmark_200.jsonl) 共 200 道 Python 编程与算法题，由 **HumanEval 全量 164 题**（全部标准解已通过执行器校验）与 **LiveCodeBench v6 抽样 36 题**（2025 年 LeetCode 赛题，按 `easy/medium/hard` 各 12 题分层抽样）组成，严格隔离推理期公开样例与终评隐藏单测。对照路线如下：

- `single_small`：单个小模型直接生成代码，作为下界基线。
- `multi_small_vote`：多个小模型并行生成草稿后交叉互评并多数投票，用于复现和量化集体跑偏与幻觉附和现象。
- `hetero_judge`：小模型并行出草稿 + 公开样例单测预检 + 前沿模型拆解边界并裁判收口（已有候选正确时仅输出 `SELECT <id>`，均存在缺陷时再做最小 `PATCH` 修补）。
- `single_frontier`：单个前沿模型直接生成代码，作为上界与成本参照。

核心评估指标：

- **单元测试 Pass@1** 与 **Oracle Pass@K**（用于拆分小模型候选池上限、投票附和失误率及裁判选优/修补增益）。
- **前沿模型 Token 占比** 及 **Prompt / Completion 分项均值**（便于精确评估裁判机制对输出端成本的节省效果）。

| 实验路线 | 题量规模 | Pass@1 | Oracle Pass@K | 小模型 Tokens/题 | 前沿 Tokens/题 (In/Out) | 前沿 Token 占比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `single_small` | TBD | TBD | TBD | TBD | TBD | TBD |
| `multi_small_vote` | TBD | TBD | TBD | TBD | TBD | TBD |
| `hetero_judge` | TBD | TBD | TBD | TBD | TBD | TBD |
| `single_frontier` | TBD | TBD | TBD | TBD | TBD | TBD |

## 3. 当前进度（Roadmap）

- [x] 最小评测框架搭建（子进程超时单测执行器、4 组对照流水线、API 重试、断点续跑与草稿缓存）
- [x] 云端 OpenAI 兼容接口（兼本地 Ollama）统一适配与结果归因分析脚本
- [x] 200 题基准集整理与校验（HumanEval 全量 164 题 + LiveCodeBench v6 分层抽样 36 题）
- [ ] 小模型基线跑测（`single_small` 与 `multi_small_vote` 200 题跑分及附和错因统计）
- [ ] 前沿模型对照与消融实验（`hetero_judge` 与 `single_frontier` 的成本-通过率对比）

## 4. 目录结构与快速运行

```text
.
├── configs/models.example.yaml  # 小模型组与前沿裁判模型配置模板
├── data/
│   ├── sample_tasks.jsonl       # 3 道内置示例题（快速冒烟测试用）
│   └── benchmark_200.jsonl      # 200 题正式基准集（HumanEval 164 + LiveCodeBench v6 36）
├── src/
│   ├── llm_client.py            # OpenAI 兼容客户端、指数退避重试与分角色 Token 统计
│   ├── evaluator.py             # 带超时控制的隔离子进程单测执行器
│   └── pipelines.py             # 4 组实验对照路线的具体实现
├── scripts/
│   ├── prepare_dataset.py       # 可复现构建与校验 200 题基准集
│   ├── run_eval.py              # 命令行评测入口（支持 --resume 与 --draft-cache）
│   └── analyze_results.py       # 汇总 Pass@1、Token 占比与附和失误归因报告
└── requirements.txt             # 依赖列表（openai / pyyaml / python-dotenv）
```

### 安装与配置

环境要求 Python 3.10+：

```bash
pip install -r requirements.txt
cp .env.example .env
cp configs/models.example.yaml configs/models.yaml
```

在 `.env` 中填入云端 OpenAI 兼容 API 的 `SMALL_BASE_URL` / `SMALL_API_KEY` 与 `FRONTIER_BASE_URL` / `FRONTIER_API_KEY`（如改用本地 Ollama，将 `SMALL_BASE_URL` 设为 `http://localhost:11434/v1`、`SMALL_API_KEY` 设为 `ollama` 即可），并在 `configs/models.yaml` 中核对对应平台的模型 ID。

### 离线联调（Mock 模式）

```bash
python scripts/run_eval.py --pipeline all --dataset data/sample_tasks.jsonl --draft-cache results/sample_drafts_mock.jsonl --mock
python scripts/analyze_results.py --include-mock
```

### 正式实验运行示例（200 题基准集）

建议使用 `--draft-cache` 让 `single_small`、`multi_small_vote`、`hetero_judge` 复用同一批小模型候选草稿，保证对照公平并减少小模型重复调用开销：

```bash
# 先用前 10 题做云端接口联调冒烟测试
python scripts/run_eval.py --pipeline all --dataset data/benchmark_200.jsonl --limit 10 --draft-cache results/drafts_smoke.jsonl

# 全量 200 题分路线跑测（中断后可加 --resume results/<file>.jsonl 断点续跑）
python scripts/run_eval.py --pipeline single_small     --dataset data/benchmark_200.jsonl --draft-cache results/drafts_200.jsonl
python scripts/run_eval.py --pipeline multi_small_vote --dataset data/benchmark_200.jsonl --draft-cache results/drafts_200.jsonl
python scripts/run_eval.py --pipeline hetero_judge     --dataset data/benchmark_200.jsonl --draft-cache results/drafts_200.jsonl
python scripts/run_eval.py --pipeline single_frontier  --dataset data/benchmark_200.jsonl

# 汇总结果与机制诊断表
python scripts/analyze_results.py
```
