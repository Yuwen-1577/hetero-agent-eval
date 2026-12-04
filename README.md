# hetero-agent-eval (WIP)

> 状态：WIP / 搭建初期（计算机本科大二个人在研实验仓库，当前仅完成最小评测代码骨架与离线流程联调，尚未开展正式基准测试）。

## 1. 项目简介

在前期尝试用多个本地 7B/8B 小模型做代码生成与交叉投票时，经常遇到候选解法同质化、面对负数截断或空输入等边界条件时互相附和跑偏的问题，单纯增加小模型投票轮次很难提高正确率。本实验用于验证一种异构协作折中方案：由多个本地小模型并行生成候选草稿，先通过题目公开样例做客观执行预检，再交由单个前沿模型拆解边界条件并担任裁判收口。核心目标是检验该方案能否在大幅压低前沿模型 Token 消耗（尤其是输出端生成开销）的前提下，在编程与算法题上逼近单前沿模型直出的通过率。

## 2. 实验设计与指标

计划从 HumanEval 与 LiveCodeBench 中抽样 150–200 道 Python 编程与算法题构建测试集（当前仓库内置 3 道轻量算法题用于验证评测链路），对比以下 3 组路线：

- `single_small`：单个本地小模型直接生成代码，作为基础下界基线。
- `multi_small_vote`：多个本地小模型并行生成候选代码后交叉互评并多数投票，用于复现和量化小模型集体跑偏与幻觉附和现象。
- `hetero_judge`：本地小模型并行生成草稿 + 公开样例单测预检 + 前沿模型拆解边界并裁判收口（已有候选完全正确时仅输出选择编号，均存在缺陷时再做最小代码修补）。

核心评估指标：

- **单元测试 Pass@1**：最终收口代码在带超时隔离的子进程中一次性通过隐藏测试用例的比例。
- **前沿模型 Token 占比**：前沿模型消耗的 Prompt / Completion Tokens 占总 Token 消耗的比例及单题均值。

| 实验路线 | 题量规模 | Pass@1 | 本地模型 Tokens/题 | 前沿模型 Tokens/题 | 前沿模型 Token 占比 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `single_small` | TBD | TBD | TBD | TBD | TBD |
| `multi_small_vote` | TBD | TBD | TBD | TBD | TBD |
| `hetero_judge` | TBD | TBD | TBD | TBD | TBD |

## 3. 当前进度（Roadmap）

- [x] 最小评测框架搭建（子进程超时单测执行器、3 组对照流水线、分角色 Token 统计）
- [x] 本地模型（Ollama）与云端 OpenAI 兼容接口适配及 `--mock` 离线自检模式
- [ ] 200 题基准集整理（从 HumanEval / LiveCodeBench 抽样并分离公开样例与隐藏单测）
- [ ] 本地小模型基线跑测（`single_small` 与 `multi_small_vote` 跑分及错题归因）
- [ ] 前沿模型对照与消融实验（`hetero_judge` 与单前沿模型直出的成本-通过率对比）

## 4. 目录结构与快速运行

```text
.
├── configs/models.example.yaml  # 本地小模型组与前沿裁判模型配置模板
├── data/sample_tasks.jsonl      # 3 道内置算法示例题（含公开样例与完整单测）
├── src/
│   ├── llm_client.py            # OpenAI 兼容客户端与 Token 统计封装
│   ├── evaluator.py             # 带超时控制的隔离子进程单测执行器
│   └── pipelines.py             # 3 组实验路线的具体实现
├── scripts/run_eval.py          # 命令行评测入口（JSONL 结果写入 results/）
└── requirements.txt             # 依赖列表（openai / pyyaml / python-dotenv）
```

### 安装与配置

环境要求 Python 3.10+：

```bash
pip install -r requirements.txt
cp .env.example .env
cp configs/models.example.yaml configs/models.yaml
```

### 离线跑通流程（Mock 模式）

无需启动本地模型或填写 API Key，验证 3 组流水线、单测执行器与结果落盘：

```bash
python scripts/run_eval.py --pipeline all --dataset data/sample_tasks.jsonl --mock
```

### 接入本地 Ollama 与前沿模型运行

确保本地 Ollama 已拉取 `configs/models.yaml` 中声明的模型，并在 `.env` 中配置 `FRONTIER_BASE_URL` 与 `FRONTIER_API_KEY`：

```bash
ollama pull qwen2.5-coder:7b
ollama pull deepseek-coder:6.7b
ollama pull llama3.1:8b

# 运行本地单小模型基线
python scripts/run_eval.py --pipeline single_small --dataset data/sample_tasks.jsonl

# 运行异构裁判路线
python scripts/run_eval.py --pipeline hetero_judge --dataset data/sample_tasks.jsonl
```

单题评测结果、错误栈与 Token 消耗明细以 JSONL 格式保存在 `results/` 目录下。
