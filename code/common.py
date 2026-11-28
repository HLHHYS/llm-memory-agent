"""共享配置与 DeepSeek 客户端封装。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    load_dotenv(REPO_ROOT / ".env")
    return {
        "base_url": os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        "api_key": os.getenv("DEEPSEEK_API_KEY", ""),
        "model": os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        "embedding_model": os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
    }


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def make_client(cfg: dict) -> OpenAI:
    if not cfg["api_key"]:
        raise RuntimeError("DEEPSEEK_API_KEY 为空，请先在 .env 里填入 key")
    return OpenAI(api_key=cfg["api_key"], base_url=cfg["base_url"])


def make_embedder(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def chat(
    client: OpenAI,
    model: str,
    messages: list[dict],
    temperature: float = 0.0,
) -> LLMResult:
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
    )
    text = resp.choices[0].message.content or ""
    usage = resp.usage
    return LLMResult(
        text=text,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
    )
