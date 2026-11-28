"""exp0-baseline：跑一段示例对话，实测贪心固化的 token 消耗与问答精度。

运行方式（在仓库根目录）：
    python code/run_baseline.py
"""

from __future__ import annotations

import json
from pathlib import Path

from common import load_config, make_client, make_embedder
from memory import GreedyMemory
from metrics import Metrics, save_metrics

SAMPLE_CONVERSATION = [
    "User: My name is Alice, I live in Shanghai and I love hiking.",
    "Assistant: Nice to meet you Alice! I'll remember that.",
    "User: Next month I am moving to Beijing for work.",
    "Assistant: Got it, that's a big move.",
    "User: My favorite coffee is a flat white, no sugar.",
]

QA_PAIRS = [
    ("What is the user's name?", "alice"),
    ("Which city is the user moving to?", "beijing"),
    ("What coffee does the user like?", "flat white"),
]


def main() -> None:
    cfg = load_config()
    client = make_client(cfg)
    embedder = make_embedder(cfg["embedding_model"])
    memory = GreedyMemory(client, cfg["model"], embedder)

    for turn in SAMPLE_CONVERSATION:
        memory.add_turn(turn)

    correct = 0
    answers = []
    for question, expected in QA_PAIRS:
        answer = memory.query(question)
        answers.append(
            {"question": question, "expected": expected, "answer": answer}
        )
        if expected in answer.lower():
            correct += 1
    precision = 100.0 * correct / len(QA_PAIRS)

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
            notes=f"greedy consolidation, {stats['num_facts']} facts",
        ),
    )

    print(
        json.dumps(
            {"stats": stats, "precision": precision, "answers": answers},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
