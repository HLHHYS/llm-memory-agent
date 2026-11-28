"""通用实验入口。

用法（在仓库根目录）：
    python code/run_experiment.py exp1-trigger --gate 0.90
    python code/run_experiment.py exp0-baseline --baseline
"""

from __future__ import annotations

import argparse

from memory import GreedyMemory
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
    args = parser.parse_args()

    def factory(client, model, embedder):
        return GreedyMemory(
            client, model, embedder, novelty_threshold=args.gate
        )

    compared_to = "" if args.baseline else "exp0-baseline"
    notes_extra = (
        "greedy consolidation"
        if args.gate is None
        else f"novelty gate={args.gate}"
    )
    run_pipeline(
        experiment_name=args.experiment,
        memory_factory=factory,
        baseline=args.baseline,
        compared_to=compared_to,
        notes_extra=notes_extra,
    )


if __name__ == "__main__":
    main()
