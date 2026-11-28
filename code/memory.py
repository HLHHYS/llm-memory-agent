"""贪心固化记忆基线（复现 Mem0 类系统的 eager consolidation 逻辑）。

后续实验（触发式、批量、压缩）都在这个类的基础上做变体。
"""

from __future__ import annotations

import numpy as np

from common import chat

EXTRACT_SYSTEM = (
    "You are a memory extractor. From the user's message, extract only the "
    "new, concrete facts, preferences, or events worth remembering. "
    "Output one fact per line, as a plain numbered list. "
    "If there is nothing worth remembering, output exactly: - none"
)

QUERY_SYSTEM = (
    "Answer the question using ONLY the memory facts provided. "
    "If the facts do not contain the answer, reply with exactly 'unknown'."
)


class GreedyMemory:
    """每来一轮都调用 LLM 抽取事实并入库，查询时检索 top-k 后再调用 LLM 作答。"""

    def __init__(
        self,
        client,
        model: str,
        embedder,
        novelty_threshold: float | None = None,
    ):
        self.client = client
        self.model = model
        self.embedder = embedder
        self.novelty_threshold = novelty_threshold
        self.skipped_turns = 0
        self.facts: list[str] = []
        self.fact_emb: np.ndarray | None = None

        self.build_prompt_tokens = 0
        self.build_completion_tokens = 0
        self.query_prompt_tokens = 0
        self.query_completion_tokens = 0
        self.llm_calls_build = 0
        self.llm_calls_query = 0

    def add_turn(self, text: str) -> None:
        # 新颖性触发：若本轮内容与已有记忆高度重复，则跳过 LLM 抽取。
        if self.novelty_threshold is not None and self.facts:
            emb = np.asarray(self.embedder.encode([text])[0], dtype="float32")
            emb = emb / (np.linalg.norm(emb) + 1e-9)
            normed = self.fact_emb / (
                np.linalg.norm(self.fact_emb, axis=1, keepdims=True) + 1e-9
            )
            if float((normed @ emb).max()) >= self.novelty_threshold:
                self.skipped_turns += 1
                return
        messages = [
            {"role": "system", "content": EXTRACT_SYSTEM},
            {"role": "user", "content": text},
        ]
        result = chat(self.client, self.model, messages)
        self.build_prompt_tokens += result.prompt_tokens
        self.build_completion_tokens += result.completion_tokens
        self.llm_calls_build += 1

        for line in result.text.splitlines():
            fact = line.strip()
            if not fact or fact.lower() == "- none":
                continue
            fact = fact.lstrip("-*#0123456789.() ").strip()
            if fact:
                self._add_fact(fact)

    def _add_fact(self, fact: str) -> None:
        emb = np.asarray(self.embedder.encode([fact])[0], dtype="float32")
        if self.fact_emb is None:
            self.fact_emb = emb[None, :]
        else:
            self.fact_emb = np.vstack([self.fact_emb, emb])
        self.facts.append(fact)

    def retrieve(self, question: str, top_k: int = 5) -> list[str]:
        if not self.facts:
            return []
        q = np.asarray(self.embedder.encode([question])[0], dtype="float32")
        q = q / (np.linalg.norm(q) + 1e-9)
        emb = self.fact_emb / (
            np.linalg.norm(self.fact_emb, axis=1, keepdims=True) + 1e-9
        )
        scores = emb @ q
        idx = np.argsort(-scores)[: min(top_k, len(self.facts))]
        return [self.facts[i] for i in idx]

    def query(self, question: str, top_k: int = 5) -> str:
        facts = self.retrieve(question, top_k)
        context = "\n".join(f"- {f}" for f in facts) if facts else "(empty memory)"
        messages = [
            {"role": "system", "content": QUERY_SYSTEM},
            {
                "role": "user",
                "content": f"Memory facts:\n{context}\n\nQuestion: {question}",
            },
        ]
        result = chat(self.client, self.model, messages)
        self.query_prompt_tokens += result.prompt_tokens
        self.query_completion_tokens += result.completion_tokens
        self.llm_calls_query += 1
        return result.text

    def stats(self) -> dict:
        return {
            "build_tokens": self.build_prompt_tokens + self.build_completion_tokens,
            "query_tokens": self.query_prompt_tokens + self.query_completion_tokens,
            "llm_calls_build": self.llm_calls_build,
            "llm_calls_query": self.llm_calls_query,
            "num_facts": len(self.facts),
            "skipped_turns": self.skipped_turns,
        }
