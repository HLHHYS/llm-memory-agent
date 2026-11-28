# 智能体工作约定（人机协作路径）

本文件约束"我"（编码智能体）如何执行这个项目。人在环上做方向决策与最终审查，我在环里干活。

## 纪律

- 一次只做一个实验；改完代码先跑 `python -m pytest tests/ -q`，再校验 `metrics.json`，全部通过才 commit。
- 一次实验一个 commit，message 格式：`exp<N>-<name>: <关键指标变化>`。
- 禁止提交 `.env`、API key、缓存、模型权重、`.db` 等（见 `.gitignore`）。
- 所有随机过程固定 seed；LLM 调用固定模型版本、temperature 与 prompt 模板。
- 数字一律以 `metrics.json` 为准，报告引用数字时必须能回溯到对应文件与 commit。
- 失败的实验保留在分支或独立 commit，不删除。
- 遇到需要人决策的事（换后端、加预算、引入真实数据、是否继续下一轮迭代）停下提问，不自行扩权。

## 自检查与自改进循环

每个子任务走：写代码 → 跑验收（pytest + schema）→ 不通过则读报错、改、重跑（每任务最多 3 轮）→ 通过则 commit。
没有可执行验收脚本的改动不允许直接宣称"完成"。

## 复现要求

- 依赖锁在 `requirements.txt`（或 `uv.lock`）；
- 评测子集、随机种子、模型版本写入 `README.md` 或实验目录的 `config.json`；
- 密钥走 `.env`（用 `.env.example` 占位），绝不进版本库。
