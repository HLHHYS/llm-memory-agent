"""记忆实现：贪心固化 + 可选的新颖性门控 / 批量固化。"""

from __future__ import annotations

import numpy as np

from common import chat

EXTRACT_SYSTEM = (
    "You are a memory extractor. From the message(s) below, extract only the new, "
    "concrete facts, preferences, or events worth remembering. Merge duplicates. "
    "Output one fact per line, as a plain numbered list. "
    "If there is nothing worth remembering, output exactly: - none"
)

COMPRESS_SYSTEM = (
    "You are a memory extractor. From the message(s) below, extract every new, "
    "concrete fact, preference, or event as an ultra-short clause (subject + key "
    "detail, no filler words). Keep each distinct item as its own line; only merge "
    "exact duplicates. Output one clause per line. If there is nothing worth "
    "remembering, output exactly: - none"
)

QUERY_SYSTEM = (
    "Answer the question using ONLY the memory facts provided. "
    "If the facts do not contain the answer, reply with exactly 'unknown'."
)


class GreedyMemory:
    def __init__(
        self,
        client,
        model: str,
        embedder,
        novelty_threshold: float | None = None,
        batch_size: int | None = None,
        compress: bool = False,
    ):
        self.client = client
        self.model = model
        self.embedder = embedder
        self.novelty_threshold = novelty_threshold
        self.batch_size = batch_size
        self.compress = compress
        self.pending: list[str] = []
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
        # 新颖性门控：与已有记忆高度重复则跳过。
        if self.novelty_threshold is not None and self.facts:
            emb = np.asarray(self.embedder.encode([text])[0], dtype="float32")
            emb = emb / (np.linalg.norm(emb) + 1e-9)
            normed = self.fact_emb / (
                np.linalg.norm(self.fact_emb, axis=1, keepdims=True) + 1e-9
            )
            if float((normed @ emb).max()) >= self.novelty_threshold:
                self.skipped_turns += 1
                return

        if self.batch_size is not None:
            self.pending.append(text)
            if len(self.pending) >= self.batch_size:
                self._extract(self.pending)
                self.pending = []
            return

        self._extract([text])

    def flush(self) -> None:
        if self.pending:
            self._extract(self.pending)
            self.pending = []

    def _extract(self, texts: list[str]) -> None:
        content = "\n".join(f"- {t}" for t in texts)
        system = COMPRESS_SYSTEM if self.compress else EXTRACT_SYSTEM
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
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


RAW_QUERY_SYSTEM = (
    "Answer the question using ONLY the conversation excerpts provided below. "
    "If they do not contain the answer, reply with exactly 'unknown'."
)


class RawMemory:
    """检索式记忆：不做抽取，直接存原始轮次，查询时检索原文作答。

    构建阶段零 LLM 调用（build token = 0），省掉"抽取丢信息"的问题，
    代价是查询时要把检索到的原文喂给 LLM。
    """

    def __init__(self, client, model: str, embedder, top_k: int = 5):
        self.client = client
        self.model = model
        self.embedder = embedder
        self.top_k = top_k
        self.turns: list[str] = []
        self.turn_emb: np.ndarray | None = None

        self.query_prompt_tokens = 0
        self.query_completion_tokens = 0
        self.llm_calls_query = 0

    @property
    def facts(self) -> list[str]:
        return self.turns

    def add_turn(self, text: str) -> None:
        emb = np.asarray(self.embedder.encode([text])[0], dtype="float32")
        if self.turn_emb is None:
            self.turn_emb = emb[None, :]
        else:
            self.turn_emb = np.vstack([self.turn_emb, emb])
        self.turns.append(text)

    def flush(self) -> None:
        return None

    def retrieve(self, question: str) -> list[str]:
        if not self.turns:
            return []
        q = np.asarray(self.embedder.encode([question])[0], dtype="float32")
        q = q / (np.linalg.norm(q) + 1e-9)
        emb = self.turn_emb / (
            np.linalg.norm(self.turn_emb, axis=1, keepdims=True) + 1e-9
        )
        scores = emb @ q
        idx = np.argsort(-scores)[: min(self.top_k, len(self.turns))]
        return [self.turns[i] for i in idx]

    def query(self, question: str) -> str:
        excerpts = self.retrieve(question)
        context = "\n---\n".join(excerpts) if excerpts else "(empty memory)"
        messages = [
            {"role": "system", "content": RAW_QUERY_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Conversation excerpts:\n{context}\n\nQuestion: {question}"
                ),
            },
        ]
        result = chat(self.client, self.model, messages)
        self.query_prompt_tokens += result.prompt_tokens
        self.query_completion_tokens += result.completion_tokens
        self.llm_calls_query += 1
        return result.text

    def stats(self) -> dict:
        return {
            "build_tokens": 0,
            "query_tokens": self.query_prompt_tokens + self.query_completion_tokens,
            "llm_calls_build": 0,
            "llm_calls_query": self.llm_calls_query,
            "num_facts": len(self.turns),
            "skipped_turns": 0,
        }
