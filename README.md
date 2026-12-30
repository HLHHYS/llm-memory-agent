# 面向长期 LLM Agent 的高效记忆构建与查询

《人工智能与数学》课程选题五的可复现研究仓库。目标：在固定 LLM 后端与评测数据上，
改进记忆构建的 token 效率（方向灯塔：构建 token 降 50%），并完整记录探索过程。

## 目录结构

```
code/         # 基线、各优化变体、指标工具
data/         # 实验输入：对话 + 问答对（示例或 LongMemEval 子集）
experiments/  # 每个实验一个目录：config.json + metrics.json + 图
results/      # 汇总对比表
reports/      # 阶段笔记与 AI 探索日志
tests/        # 验收测试（schema 校验等）
TASK.md       # 任务规格与验收标准
AGENTS.md     # 智能体工作约定
reproduce.ps1 # 一键复现入口
```

## 快速开始

1. 安装依赖：`pip install -r requirements.txt`
2. 复制环境变量模板：`copy .env.example .env`，填入 DeepSeek key（embedding 默认本地模型，无需额外 key）
3. 跑验收：`python -m pytest tests/ -q`
4. 跑基线实验：`python code/run_baseline.py`（产出 `experiments/exp0-baseline/metrics.json`）
5. 一键复现：`./reproduce.ps1`

> 当前 `run_baseline.py` 用一段示例对话做冒烟测试；正式评测数据（LongMemEval-S 子集）在下一阶段接入。

## 课程报告

完整课程报告见 [docs/course-report.docx](docs/course-report.docx)。

期末汇报 PPT 见 [docs/期末汇报.pptx](docs/期末汇报.pptx)。
