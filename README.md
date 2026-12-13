# hetero-agent-eval (WIP)

> 状态：WIP / 基准集、门控消融与模拟预实验就绪（计算机本科大二个人在研实验仓库，已完成 200 题基准集校验、单测验证与参数化模拟预实验，尚未开展真实云端模型跑测）。

## 1. 项目简介

在前期尝试用多个 7B/8B 小模型做代码生成与交叉投票时，经常遇到候选解法同质化、面对负数截断或空输入等边界条件时互相附和跑偏的现象，单纯增加投票轮次很难提高正确率。本实验用于验证一种异构协作方案：由多个小模型并行生成候选草稿，先通过题目公开样例做客观执行预检，再交由单个前沿模型拆解边界条件并担任裁判收口。核心目标是检验该方案能否在压低前沿模型 Token 消耗（尤其是输出端生成开销）的前提下，在编程与算法题上逼近单前沿模型直出的通过率。

## 2. 实验设计与指标

评测集 [benchmark_200.jsonl](data/benchmark_200.jsonl) 共 200 道 Python 编程与算法题，由 **HumanEval 全量 164 题**（164/164 标准解已通过执行器校验，其中 111 题提取出有效公开断言）与 **LiveCodeBench v6 抽样 36 题**（2025 年 LeetCode 赛题，`easy/medium/hard` 各 12 题）组成，严格隔离推理期公开样例与终评隐藏单测。

正式实验对比以下 5 组路线：

- `single_small`：单个小模型直出基线（下界参照）。
- `multi_small_vote`：多个小模型并行出草稿 + 交叉互评多数投票（用于量化集体跑偏与附和失误率）。
- `hetero_judge`：基础异构裁判（全量草稿 + 公开样例预检送前沿模型执行 `SELECT` / `PATCH` 收口）。
- `hetero_gated`：门控剪枝消融版（针对预实验发现的 Input Token 膨胀问题，仅送通过公开样例的去重草稿；全败时直接转前沿干净求解；支持 `--fast-exit` 置信早退开关）。
- `single_frontier`：单个前沿模型直出基线（上界与成本参照）。

核心评估指标为 **单元测试 Pass@1**、**Oracle Pass@K**（拆分候选池上限与投票附和失误率）以及 **前沿模型 Token 占比与差异化输入/输出费用估算**。正式实测前已完成基于 200 题静态审计与高斯 Copula 关联失效的参数化模拟预实验，详见 [pilot_simulation.md](docs/pilot_simulation.md)（仅用于预算测算与提出待检验假设 H1–H4，非真实模型跑分）。

| 实验路线 | 题量规模 | Pass@1 | Oracle Pass@K | 小模型 Tokens/题 | 前沿 Tokens/题 (In/Out) | 前沿 Token 占比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `single_small` | TBD | TBD | TBD | TBD | TBD | TBD |
| `multi_small_vote` | TBD | TBD | TBD | TBD | TBD | TBD |
| `hetero_judge` | TBD | TBD | TBD | TBD | TBD | TBD |
| `hetero_gated` | TBD | TBD | TBD | TBD | TBD | TBD |
| `single_frontier` | TBD | TBD | TBD | TBD | TBD | TBD |

## 3. 当前进度（Roadmap）

- [x] 最小评测框架搭建（子进程超时单测执行器、5 组对照/消融流水线、API 重试、断点续跑与草稿缓存）
- [x] 云端 OpenAI 兼容接口（兼本地 Ollama）适配、单元测试套件与成本加权归因分析脚本
- [x] 200 题基准集构建与参数化模拟预实验（明确 H1–H4 待证伪假设与 `$1–$3` 量级预算测算）
- [ ] 小模型基线跑测（`single_small` 与 `multi_small_vote` 200 题真实跑分及附和错因归因）
- [ ] 前沿模型对照与消融实验（`hetero_judge`、`hetero_gated` 与 `single_frontier` 的真实成本-通过率对比）

## 4. 目录结构与快速运行

```text
.
├── configs/models.example.yaml  # 小模型组与前沿裁判模型配置模板（含参考单价字段）
├── data/
│   ├── sample_tasks.jsonl       # 3 道内置示例题（快速冒烟测试用）
│   └── benchmark_200.jsonl      # 200 题正式基准集（HumanEval 164 + LiveCodeBench v6 36）
├── docs/pilot_simulation.md     # 200 题静态审计与关联失效模拟预实验报告（非实测跑分）
├── src/
│   ├── llm_client.py            # OpenAI 兼容客户端、指数退避重试与分角色 Token/费用统计
│   ├── evaluator.py             # 带超时控制的隔离子进程单测执行器
│   └── pipelines.py             # 5 组实验与消融路线的实现
├── scripts/
│   ├── prepare_dataset.py       # 可复现构建与校验 200 题基准集
│   ├── run_eval.py              # 命令行评测入口（支持 --resume / --draft-cache / --fast-exit）
│   ├── analyze_results.py       # 汇总 Pass@1、估算费用与附和失误归因报告
│   └── run_pilot_sim.py         # 复现 200 题预算测算与参数化模拟预实验
├── tests/test_harness.py        # 执行器、路由门控与缓存单元测试
└── requirements.txt             # 依赖列表（openai / pyyaml / python-dotenv）
```

### 安装与配置

环境要求 Python 3.10+：

```bash
pip install -r requirements.txt
cp .env.example .env
cp configs/models.example.yaml configs/models.yaml
```

在 `.env` 中配置 `SMALL_BASE_URL` / `SMALL_API_KEY` 与 `FRONTIER_BASE_URL` / `FRONTIER_API_KEY`（若使用本地 Ollama，将 `SMALL_BASE_URL` 设为 `http://localhost:11434/v1`、`SMALL_API_KEY` 设为 `ollama` 即可）。

### 单测、离线联调与复现模拟预实验

```bash
python -m unittest discover -s tests -v
python scripts/run_eval.py --pipeline all --dataset data/sample_tasks.jsonl --draft-cache results/sample_drafts_mock.jsonl --mock
python scripts/analyze_results.py --include-mock
python scripts/run_pilot_sim.py --trials 50 --seed 42
```

### 正式云端实验运行示例（200 题基准集）

```bash
# 先用前 10 题做云端接口与费用冒烟验证
python scripts/run_eval.py --pipeline all --dataset data/benchmark_200.jsonl --limit 10 --draft-cache results/drafts_smoke.jsonl

# 全量 200 题分路线跑测（复用同一草稿池保证公平对照；中断后可加 --resume 续跑）
python scripts/run_eval.py --pipeline single_small     --dataset data/benchmark_200.jsonl --draft-cache results/drafts_200.jsonl
python scripts/run_eval.py --pipeline multi_small_vote --dataset data/benchmark_200.jsonl --draft-cache results/drafts_200.jsonl
python scripts/run_eval.py --pipeline hetero_judge     --dataset data/benchmark_200.jsonl --draft-cache results/drafts_200.jsonl
python scripts/run_eval.py --pipeline hetero_gated     --dataset data/benchmark_200.jsonl --draft-cache results/drafts_200.jsonl
python scripts/run_eval.py --pipeline hetero_gated     --dataset data/benchmark_200.jsonl --draft-cache results/drafts_200.jsonl --fast-exit
python scripts/run_eval.py --pipeline single_frontier  --dataset data/benchmark_200.jsonl

# 汇总结果与机制诊断表
python scripts/analyze_results.py
```
