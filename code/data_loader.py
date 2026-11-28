"""从 data/ 读取实验输入（对话 + 问答对）。"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_input(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if "conversation" not in data or "qa" not in data:
        raise ValueError(f"{path} 缺少 conversation 或 qa 字段")
    return data["conversation"], data["qa"]


def resolve_input() -> tuple[list, list, str]:
    data_dir = REPO_ROOT / "data"
    for name in ("longmemeval_subset.json", "sample_input.json"):
        path = data_dir / name
        if path.exists():
            conversation, qa = load_input(path)
            return conversation, qa, name
    raise FileNotFoundError(
        "data/ 下没有可用输入文件，请先放入 longmemeval_subset.json 或 sample_input.json"
    )
