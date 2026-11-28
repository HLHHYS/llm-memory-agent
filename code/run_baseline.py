"""exp0-baseline 入口（等价于 run_experiment.py exp0-baseline --baseline）。"""

from __future__ import annotations

from memory import GreedyMemory
from pipeline import run_pipeline


def main() -> None:
    def factory(client, model, embedder):
        return GreedyMemory(client, model, embedder)

    run_pipeline(
        experiment_name="exp0-baseline",
        memory_factory=factory,
        baseline=True,
        compared_to="",
        notes_extra="greedy consolidation",
    )


if __name__ == "__main__":
    main()
