"""exp0-baseline：读取 data/ 下的实验输入，实测贪心固化的 token 消耗与精度。

数据优先级：data/longmemeval_subset.json > data/sample_input.json
运行方式（在仓库根目录）：
    python code/run_baseline.py
"""

from __future__ import annotations

import json
from pathlib import Path

from common import (
    judge_correct,
    load_config,
    make_client,
    make_embedder,
)
from data_loader import resolve_input
from memory import GreedyMemory
from metrics import Metrics, save_metrics


def substring_match(expected: str, answer: str) -> bool:
    return str(expected).lower() in str(answer).lower()


def main() -> None:
    scenarios, source = resolve_input()
    cfg = load_config()
    client = make_client(cfg)
    embedder = make_embedder(cfg["embedding_model"])

    totals = {
        "build_tokens": 0,
        "query_tokens": 0,
        "llm_calls_build": 0,
        "llm_calls_query": 0,
        "num_facts": 0,
    }
    judge_tokens = 0
    judge_calls = 0
    correct = 0
    total_questions = 0
    answers = []
    facts_dump = []

    for scenario in scenarios:
        memory = GreedyMemory(client, cfg["model"], embedder)
        for turn in scenario["conversation"]:
            memory.add_turn(turn)
        facts_dump.append({"id": scenario["id"], "facts": memory.facts})

        for item in scenario["qa"]:
            question = str(item["question"])
            expected = str(item["answer"])
            answer = memory.query(question)
            ok, jt = judge_correct(client, cfg["model"], question, expected, answer)
            correct += int(ok)
            total_questions += 1
            judge_calls += 1
            judge_tokens += jt
            answers.append(
                {
                    "id": scenario["id"],
                    "question": question,
                    "expected": expected,
                    "answer": answer,
                    "correct": ok,
                    "substring_match": substring_match(expected, answer),
                }
            )

        stats = memory.stats()
        for key in (
            "build_tokens",
            "query_tokens",
            "llm_calls_build",
            "llm_calls_query",
            "num_facts",
        ):
            totals[key] += stats[key]

    precision = 100.0 * correct / total_questions
    out_dir = Path("experiments/exp0-baseline")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "answers.json").write_text(
        json.dumps(answers, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "facts.json").write_text(
        json.dumps(facts_dump, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "model": cfg["model"],
                "embedding_model": cfg["embedding_model"],
                "top_k": 5,
                "temperature": 0.0,
                "data": source,
                "scenarios": len(scenarios),
                "judge": cfg["model"],
                "judge_calls": judge_calls,
                "judge_tokens": judge_tokens,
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
            build_tokens=totals["build_tokens"],
            query_tokens=totals["query_tokens"],
            precision=round(precision, 2),
            llm_calls_build=totals["llm_calls_build"],
            llm_calls_query=totals["llm_calls_query"],
            notes=(
                f"greedy consolidation, {len(scenarios)} scenarios, "
                f"{totals['num_facts']} facts, data={source}, LLM-judge scoring"
            ),
        ),
    )
    print(
        json.dumps(
            {
                "data": source,
                "scenarios": len(scenarios),
                "totals": totals,
                "precision": precision,
                "judge_calls": judge_calls,
                "judge_tokens": judge_tokens,
                "answers": answers,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
