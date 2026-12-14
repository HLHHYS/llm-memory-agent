"""混合检索：top-k 事实 + top-k 原文轮次，一起交给 LLM 作答。

只复用已有实验抽取到的事实，不重新抽取（构建 token = 0）。
支持一次扫描多个 turns_k：

    python code/run_hybrid.py --facts experiments/exp0-baseline/facts.json --facts-k 5 --turns-k 1 2 3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import chat, judge_correct, load_config, make_client, make_embedder
from data_loader import resolve_input
from metrics import Metrics, save_metrics

HYBRID_SYSTEM = (
    "Answer the question using ONLY the memory facts and conversation excerpts provided. "
    "If the facts and excerpts conflict, prefer the more specific or more recent evidence. "
    "If neither contains the answer, reply with exactly 'unknown'."
)


class HybridMemory:
    def __init__(self, facts: list[str], turns: list[str], embedder):
        self.facts = facts
        self.turns = turns
        self.embedder = embedder
        self.fact_emb: np.ndarray | None = None
        self.turn_emb: np.ndarray | None = None
        self.query_tokens = 0
        self.llm_calls_query = 0

    def _ensure(self) -> None:
        if self.fact_emb is None and self.facts:
            self.fact_emb = np.asarray(self.embedder.encode(self.facts), dtype="float32")
        if self.turn_emb is None and self.turns:
            self.turn_emb = np.asarray(self.embedder.encode(self.turns), dtype="float32")

    @staticmethod
    def _top(qv: np.ndarray, emb: np.ndarray | None, items: list[str], k: int) -> list[str]:
        if not items or emb is None:
            return []
        e = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
        idx = np.argsort(-(e @ qv))[: min(k, len(items))]
        return [items[i] for i in idx]

    def query(self, question: str, facts_k: int, turns_k: int, client, model: str) -> str:
        self._ensure()
        qv = np.asarray(self.embedder.encode([question])[0], dtype="float32")
        qv = qv / (np.linalg.norm(qv) + 1e-9)
        top_facts = self._top(qv, self.fact_emb, self.facts, facts_k)
        top_turns = self._top(qv, self.turn_emb, self.turns, turns_k)
        fact_text = "\n".join(f"- {f}" for f in top_facts) if top_facts else "(none)"
        turn_text = "\n---\n".join(top_turns) if top_turns else "(none)"
        result = chat(
            client,
            model,
            [
                {"role": "system", "content": HYBRID_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"Memory facts:\n{fact_text}\n\n"
                        f"Conversation excerpts:\n{turn_text}\n\n"
                        f"Question: {question}"
                    ),
                },
            ],
        )
        self.query_tokens += result.total_tokens
        self.llm_calls_query += 1
        return result.text


def run_one(
    scenarios,
    facts_by_id,
    cfg,
    client,
    embedder,
    facts_k: int,
    turns_k: int,
) -> None:
    name = f"hybrid-f{facts_k}t{turns_k}"
    correct = 0
    total = 0
    query_tokens = 0
    calls = 0
    answers = []

    for scenario in scenarios:
        memory = HybridMemory(
            facts_by_id.get(scenario["id"], []),
            scenario["conversation"],
            embedder,
        )
        for item in scenario["qa"]:
            question = str(item["question"])
            expected = str(item["answer"])
            answer = memory.query(question, facts_k, turns_k, client, cfg["model"])
            ok, _ = judge_correct(client, cfg["model"], question, expected, answer)
            correct += int(ok)
            total += 1
            answers.append(
                {
                    "id": scenario["id"],
                    "question": question,
                    "expected": expected,
                    "answer": answer,
                    "correct": ok,
                }
            )
        query_tokens += memory.query_tokens
        calls += memory.llm_calls_query
        print(f"[{name}] scenario {scenario['id']} done", flush=True)

    precision = 100.0 * correct / total if total else 0.0
    out_dir = Path("experiments") / name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "answers.json").write_text(
        json.dumps(answers, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "facts_k": facts_k,
                "turns_k": turns_k,
                "model": cfg["model"],
                "embedding_model": cfg["embedding_model"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    save_metrics(
        out_dir / "metrics.json",
        Metrics(
            experiment=name,
            baseline=False,
            compared_to="exp0-baseline",
            build_tokens=0,
            query_tokens=query_tokens,
            precision=round(precision, 2),
            llm_calls_build=0,
            llm_calls_query=calls,
            notes=f"hybrid: facts_k={facts_k}, turns_k={turns_k}, cached facts",
        ),
    )
    print(f"{name}: precision={precision:.2f}% ({correct}/{total}), query_tokens={query_tokens}")


def main() -> None:
    parser = argparse.ArgumentParser(description="混合检索（事实 + 原文）")
    parser.add_argument("--facts", default="experiments/exp0-baseline/facts.json")
    parser.add_argument("--facts-k", type=int, default=5)
    parser.add_argument("--turns-k", nargs="+", type=int, default=[3])
    args = parser.parse_args()

    scenarios, _ = resolve_input()
    facts_data = json.loads(Path(args.facts).read_text(encoding="utf-8"))
    facts_by_id = {item["id"]: item["facts"] for item in facts_data}
    cfg = load_config()
    client = make_client(cfg)
    embedder = make_embedder(cfg["embedding_model"])

    for turns_k in args.turns_k:
        run_one(scenarios, facts_by_id, cfg, client, embedder, args.facts_k, turns_k)


if __name__ == "__main__":
    main()
