"""通用实验流水线：构建记忆 → 问答 → LLM 判分 → 落盘指标。"""

from __future__ import annotations

import json
from pathlib import Path

from common import judge_correct, load_config, make_client, make_embedder
from data_loader import resolve_input
from metrics import Metrics, save_metrics


def substring_match(expected: str, answer: str) -> bool:
    return str(expected).lower() in str(answer).lower()


def run_pipeline(
    *,
    experiment_name: str,
    memory_factory,
    baseline: bool,
    compared_to: str,
    notes_extra: str,
) -> None:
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
        "skipped_turns": 0,
    }
    judge_tokens = 0
    judge_calls = 0
    correct = 0
    total_questions = 0
    answers = []
    facts_dump = []

    for i, scenario in enumerate(scenarios, 1):
        memory = memory_factory(client, cfg["model"], embedder)
        for turn in scenario["conversation"]:
            memory.add_turn(turn)
        memory.flush()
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
        for key in totals:
            totals[key] += stats.get(key, 0)
        print(f"[{experiment_name}] scenario {i}/{len(scenarios)} done", flush=True)

    precision = 100.0 * correct / total_questions
    out_dir = Path("experiments") / experiment_name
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
                "skipped_turns": totals["skipped_turns"],
                "notes_extra": notes_extra,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    save_metrics(
        out_dir / "metrics.json",
        Metrics(
            experiment=experiment_name,
            baseline=baseline,
            compared_to=compared_to,
            build_tokens=totals["build_tokens"],
            query_tokens=totals["query_tokens"],
            precision=round(precision, 2),
            llm_calls_build=totals["llm_calls_build"],
            llm_calls_query=totals["llm_calls_query"],
            notes=(
                f"{notes_extra}, {len(scenarios)} scenarios, "
                f"{totals['num_facts']} facts, data={source}, LLM-judge scoring"
            ),
        ),
    )
    print(
        json.dumps(
            {
                "experiment": experiment_name,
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
