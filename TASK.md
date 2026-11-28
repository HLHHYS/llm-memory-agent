# 任务规格：面向长期 LLM Agent 的高效记忆构建与查询

## 目标

在**固定的 LLM 后端与评测数据**上，把"每轮贪心固化"的记忆构建方式改进为更省 token 的策略，
在查询精度不显著下降的前提下降低构建 token，并完整记录探索过程。

方向灯塔：构建 token 相比基线降低 50%（课程要求是呈现完整探索路径，不要求一定达成）。

## 后端约定（可复现性）

- LLM 后端：DeepSeek（`deepseek-chat`），兼容 OpenAI 接口；
- Embedding：本地 `sentence-transformers`（DeepSeek 不提供 embedding 接口，故分离）；
- 模型版本与 temperature 固定，写入各实验目录的 `config.json`。

## 范围（做什么）

1. 跑通一个现存记忆系统（优先 Mem0，备选 A-Mem）作为基线，实测其构建 token、查询 token、精度。
2. 从实测数据中定位 token 大头，提出 2—4 个具体问题。
3. 对每个问题做"一次只改一个方向"的对照实验，产出与基线可比的数字。
4. 汇总所有实验、写差距分析与"如何继续逼近 50%"的展望。
5. 全部代码与结果通过 git 提交，保证他人可一键复现。

## 不做清单

- 不微调/训练任何模型权重；
- 不做上下文窗口扩展（那是模型层问题，超出本题范围）；
- 不使用真实私有数据，只用公开基准或自造合成数据；
- 不追求工业级 50% 指标，只要求可量化的阶段性改善。

## 验收标准（每个实验都必须满足）

1. `python -m pytest tests/ -q` 全绿；
2. 每个实验产出 `experiments/<name>/metrics.json`，且通过 `code/metrics.py` 的 schema 校验；
3. 所有随机过程固定 seed，所有 LLM 调用固定模型版本与 temperature；
4. 一次实验一个 git commit，commit message 带关键指标变化；
5. `README.md` 中给出可复现的完整命令。

## 指标定义（统一口径）

- `build_tokens`：记忆构建阶段所有 LLM 调用的输入 + 输出 token 之和；
- `query_tokens`：查询阶段所有 LLM 调用的输入 + 输出 token 之和；
- `precision`：问答精度（0—100），在固定评测子集上计算；
- `llm_calls_build` / `llm_calls_query`：构建/查询阶段的 LLM 调用次数；
- embedding 与向量库开销单独记录、不混入 token 统计，并在报告中说明口径。

## 实验计划

- `exp0-baseline`：Mem0 贪心固化基线（基准）；
- `exp1-trigger`：触发式/惰性固化（重要度阈值）；
- `exp2-batch`：每 K 轮批量固化（K=2/3/5）；
- `exp3-compress`：结构化压缩（事实三元组 + 去重合并）；
- （可选）`exp4-retrieval`：检索 top-k / rerank。

## 参照基线（来自题目 PDF 的数据表）

题目在 LongMemEval-S 上、用 GPT-4.1-mini 后端测过现有 SOTA 系统：

- Mem0、A-Mem：构建阶段 token 消耗巨大（均超过 1200K）；
- Full Context：无构建开销，但查询 token 极高、且长上下文下精度下降。

我们的目标是"构建 token 相对 SOTA 降 50%、查询 token 不额外增加、精度提升 20%"。

注意：我们后端用 DeepSeek，绝对 token 数与题目表格（GPT-4.1-mini）不可直接比，
但统计口径一致；报告中需注明后端差异。

## 交付物

- 仓库：代码、实验数据、指标、报告全部入库；
- `results/summary.md`：所有实验的汇总对比表；
- 课程报告：按"问题拆解 → 方法 → AI 探索日志 → 逐实验结论 → 差距分析 → 展望"组织。
