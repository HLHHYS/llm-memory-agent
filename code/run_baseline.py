"""exp0-baseline：读取 data/ 下的对话与问答，实测贪心固化的 token 消耗与精度。

数据优先级：data/longmemeval_subset.json > data/sample_input.json
运行方式（在仓库根目录）：
    python code/run_baseline.py
"""

from __future__ import annotations

import json
from pathlib import Path

from common import load_config, make_client, make_embedder
from data_loader import resolve_input
from memory import GreedyMemory
from metrics import Metrics, save_metrics


def is_correct(question: str, expected: str, answer: str) -> bool:
    return expected.lower() in answer.lower()


def main() -> None:
    conversation, qa, source = resolve_input()
    cfg = load_config()
    client = make_client(cfg)
    embedder = make_embedder(cfg["embedding_model"])
    memory = GreedyMemory(client, cfg["model"], embedder)

    for turn in conversation:
        memory.add_turn(turn)

    correct = 0
    answers = []
    for item in qa:
        question, expected = item["question"], item["answer"]
        answer = memory.query(question)
        ok = is_correct(question, expected, answer)
        correct += int(ok)
        answers.append(
            {
                "question": question,
                "expected": expected,
                "answer": answer,
                "correct": ok,
            }
        )
    precision = 100.0 * correct / len(qa)

    stats = memory.stats()
    out_dir = Path("experiments/exp0-baseline")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "answers.json").write_text(
        json.dumps(answers, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "model": cfg["model"],
                "embedding_model": cfg["embedding_model"],
                "top_k": 5,
                "temperature": 0.0,
                "data": source,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    save_metrics(
        out_dir / "metrics.json",
        Metrics(
            experiment="exp0-baseline",
            baseline=True,
            compared_to="",
            build_tokens=stats["build_tokens"],
            query_tokens=stats["query_tokens"],
            precision=round(precision, 2),
            llm_calls_build=stats["llm_calls_build"],
            llm_calls_query=stats["llm_calls_query"],
            notes=f"greedy consolidation, {stats['num_facts']} facts, data={source}",
        ),
    )
    print(
        json.dumps(
            {
                "data": source,
                "stats": stats,
                "precision": precision,
                "answers": answers,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
