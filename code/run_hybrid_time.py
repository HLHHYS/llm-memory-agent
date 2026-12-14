"""方案 A：时间感知 + 计数提示的混合检索。

在 hybrid-f5t2 基础上：
1. 给事实和原文编号（序号越大越靠后/越新）；
2. 检索打分 = 余弦相似度 + lam * 时间近度；
3. 提示词要求：信息冲突时以更晚（序号更大）的为准；问数量时先列清单去重再计数。

只复用已有 facts，不重新抽取（构建 token = 0）。

用法（在仓库根目录）：
    python code/run_hybrid_time.py --facts experiments/exp0-baseline/facts.json --facts-k 5 --turns-k 2 --lam 0.05
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import chat, judge_correct, load_config, make_client, make_embedder
from data_loader import resolve_input
from metrics import Metrics, save_metrics

SYSTEM = (
    "Answer the question using ONLY the memory facts and conversation excerpts provided. "
    "Both are ordered by time: a larger index or turn number means later and more recent. "
    "If information conflicts, prefer the more recent (larger number) evidence. "
    "If the question asks for a count, first list every distinct item you find, "
    "remove duplicates, then give the final count. "
    "If neither contains the answer, reply with exactly 'unknown'."
)


class TimeHybridMemory:
    def __init__(self, facts: list[str], turns: list[str], embedder, lam: float):
        self.facts = facts
        self.turns = turns
        self.embedder = embedder
        self.lam = lam
        self.fact_emb: np.ndarray | None = None
        self.turn_emb: np.ndarray | None = None
        self.query_tokens = 0
        self.llm_calls_query = 0

    def _ensure(self) -> None:
        if self.fact_emb is None and self.facts:
            self.fact_emb = np.asarray(self.embedder.encode(self.facts), dtype="float32")
        if self.turn_emb is None and self.turns:
            self.turn_emb = np.asarray(self.embedder.encode(self.turns), dtype="float32")

    def _top_idx(self, qv: np.ndarray, emb: np.ndarray | None, n: int, k: int) -> list[int]:
        if n == 0 or emb is None:
            return []
        e = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
        cos = e @ qv
        recency = np.linspace(0.0, 1.0, n) if n > 1 else np.array([0.0])
        score = cos + self.lam * recency
        idx = np.argsort(-score)[: min(k, n)]
        return sorted(idx.tolist())

    def query(self, question: str, facts_k: int, turns_k: int, client, model: str) -> str:
        self._ensure()
        qv = np.asarray(self.embedder.encode([question])[0], dtype="float32")
        qv = qv / (np.linalg.norm(qv) + 1e-9)
        fidx = self._top_idx(qv, self.fact_emb, len(self.facts), facts_k)
        tidx = self._top_idx(qv, self.turn_emb, len(self.turns), turns_k)
        fact_text = "\n".join(f"[fact {i}] {self.facts[i]}" for i in fidx) or "(none)"
        turn_text = "\n".join(f"[turn {i}] {self.turns[i]}" for i in tidx) or "(none)"
        result = chat(
            client,
            model,
            [
                {"role": "system", "content": SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"Memory facts (larger index = later):\n{fact_text}\n\n"
                        f"Conversation excerpts (larger turn = later):\n{turn_text}\n\n"
                        f"Question: {question}"
                    ),
                },
            ],
        )
        self.query_tokens += result.total_tokens
        self.llm_calls_query += 1
        return result.text


def main() -> None:
    parser = argparse.ArgumentParser(description="时间感知+计数提示的混合检索")
    parser.add_argument("--facts", default="experiments/exp0-baseline/facts.json")
    parser.add_argument("--facts-k", type=int, default=5)
    parser.add_argument("--turns-k", type=int, default=2)
    parser.add_argument("--lam", type=float, default=0.05)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    scenarios, _ = resolve_input()
    facts_data = json.loads(Path(args.facts).read_text(encoding="utf-8"))
    facts_by_id = {item["id"]: item["facts"] for item in facts_data}
    cfg = load_config()
    client = make_client(cfg)
    embedder = make_embedder(cfg["embedding_model"])

    name = args.name or f"hybrid-time-f{args.facts_k}t{args.turns_k}-lam{args.lam}"
    correct = 0
    total = 0
    query_tokens = 0
    calls = 0
    answers = []

    for scenario in scenarios:
        memory = TimeHybridMemory(
            facts_by_id.get(scenario["id"], []),
            scenario["conversation"],
            embedder,
            args.lam,
        )
        for item in scenario["qa"]:
            question = str(item["question"])
            expected = str(item["answer"])
            answer = memory.query(question, args.facts_k, args.turns_k, client, cfg["model"])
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
                "facts": args.facts,
                "facts_k": args.facts_k,
                "turns_k": args.turns_k,
                "lam": args.lam,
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
            compared_to="hybrid-f5t2",
            build_tokens=0,
            query_tokens=query_tokens,
            precision=round(precision, 2),
            llm_calls_build=0,
            llm_calls_query=calls,
            notes=f"time-aware hybrid: facts_k={args.facts_k}, turns_k={args.turns_k}, lam={args.lam}",
        ),
    )
    print(f"{name}: precision={precision:.2f}% ({correct}/{total}), query_tokens={query_tokens}")


if __name__ == "__main__":
    main()
