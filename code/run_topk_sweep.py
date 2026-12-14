"""top-k 扫描：复用已有实验抽取到的事实，只改检索条数，不重新抽取。

用法（在仓库根目录）：
    python code/run_topk_sweep.py --facts experiments/exp0-baseline/facts.json --ks 5 10 20

构建 token 记为 0（事实直接复用），只有查询和判分的 LLM 调用。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import chat, judge_correct, load_config, make_client, make_embedder
from data_loader import resolve_input
from metrics import Metrics, save_metrics

QUERY_SYSTEM = (
    "Answer the question using ONLY the memory facts provided. "
    "If the facts do not contain the answer, reply with exactly 'unknown'."
)


class CachedFacts:
    def __init__(self, facts: list[str], embedder):
        self.facts = facts
        self.embedder = embedder
        self.emb: np.ndarray | None = None
        self.query_tokens = 0
        self.llm_calls_query = 0

    def _ensure(self) -> None:
        if self.emb is None and self.facts:
            self.emb = np.asarray(self.embedder.encode(self.facts), dtype="float32")

    def retrieve(self, question: str, k: int) -> list[str]:
        self._ensure()
        if not self.facts or self.emb is None:
            return []
        qv = np.asarray(self.embedder.encode([question])[0], dtype="float32")
        qv = qv / (np.linalg.norm(qv) + 1e-9)
        emb = self.emb / (np.linalg.norm(self.emb, axis=1, keepdims=True) + 1e-9)
        idx = np.argsort(-(emb @ qv))[: min(k, len(self.facts))]
        return [self.facts[i] for i in idx]

    def query(self, question: str, k: int, client, model: str) -> str:
        top = self.retrieve(question, k)
        context = "\n".join(f"- {f}" for f in top) if top else "(empty memory)"
        result = chat(
            client,
            model,
            [
                {"role": "system", "content": QUERY_SYSTEM},
                {
                    "role": "user",
                    "content": f"Memory facts:\n{context}\n\nQuestion: {question}",
                },
            ],
        )
        self.query_tokens += result.total_tokens
        self.llm_calls_query += 1
        return result.text


def main() -> None:
    parser = argparse.ArgumentParser(description="top-k 扫描（复用缓存事实）")
    parser.add_argument("--facts", default="experiments/exp0-baseline/facts.json")
    parser.add_argument("--ks", nargs="+", type=int, default=[5, 10, 20])
    args = parser.parse_args()

    scenarios, _ = resolve_input()
    facts_data = json.loads(Path(args.facts).read_text(encoding="utf-8"))
    facts_by_id = {item["id"]: item["facts"] for item in facts_data}
    cfg = load_config()
    client = make_client(cfg)
    embedder = make_embedder(cfg["embedding_model"])

    for k in args.ks:
        correct = 0
        total = 0
        query_tokens = 0
        calls = 0
        answers = []
        for scenario in scenarios:
            memory = CachedFacts(facts_by_id.get(scenario["id"], []), embedder)
            for item in scenario["qa"]:
                question = str(item["question"])
                expected = str(item["answer"])
                answer = memory.query(question, k, client, cfg["model"])
                ok, _ = judge_correct(
                    client, cfg["model"], question, expected, answer
                )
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

        precision = 100.0 * correct / total if total else 0.0
        name = f"topk-k{k}"
        out_dir = Path("experiments") / name
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "answers.json").write_text(
            json.dumps(answers, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_dir / "config.json").write_text(
            json.dumps(
                {
                    "facts": args.facts,
                    "top_k": k,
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
                notes=f"cached facts from {args.facts}, top_k={k}",
            ),
        )
        print(f"k={k}: precision={precision:.2f}% ({correct}/{total}), query_tokens={query_tokens}")


if __name__ == "__main__":
    main()
