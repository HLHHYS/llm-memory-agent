"""通用实验入口。

用法（在仓库根目录）：
    python code/run_experiment.py exp1-trigger --gate 0.90
    python code/run_experiment.py exp0-baseline --baseline
"""

from __future__ import annotations

import argparse

from memory import GreedyMemory, RawMemory
from pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="运行记忆实验")
    parser.add_argument("experiment", help="实验名，如 exp1-trigger")
    parser.add_argument(
        "--gate",
        type=float,
        default=None,
        help="新颖性触发阈值 0-1；不设则为贪心固化",
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="标记为基线实验",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=None,
        help="每 K 轮合并成一次抽取调用（批量固化）",
    )
    parser.add_argument(
        "--compress",
        action="store_true",
        help="压缩式抽取：更短事实 + 保留不同条目、只合并完全重复",
    )
    parser.add_argument(
        "--compared-to",
        default="exp0-baseline",
        help="对比的基线实验名（默认 exp0-baseline）",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="检索式记忆：不抽取，直接存原文轮次",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="查询时检索的条目数（默认 5）",
    )
    args = parser.parse_args()

    def factory(client, model, embedder):
        if args.raw:
            return RawMemory(client, model, embedder, top_k=args.top_k)
        return GreedyMemory(
            client,
            model,
            embedder,
            novelty_threshold=args.gate,
            batch_size=args.batch,
            compress=args.compress,
        )

    compared_to = "" if args.baseline else args.compared_to
    parts = []
    if args.raw:
        parts.append(f"raw retrieval, top_k={args.top_k}")
    if args.gate is not None:
        parts.append(f"novelty gate={args.gate}")
    if args.batch is not None:
        parts.append(f"batch size={args.batch}")
    if args.compress:
        parts.append("compress")
    notes_extra = ", ".join(parts) if parts else "greedy consolidation"
    run_pipeline(
        experiment_name=args.experiment,
        memory_factory=factory,
        baseline=args.baseline,
        compared_to=compared_to,
        notes_extra=notes_extra,
    )


if __name__ == "__main__":
    main()
