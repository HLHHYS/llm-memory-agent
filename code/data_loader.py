"""从 data/ 读取实验输入，统一成 scenario 列表。

一个 scenario = {"id", "conversation": [turn, ...], "qa": [{"question","answer"}, ...]}
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _from_instances(data: dict) -> list[dict]:
    scenarios = []
    for ex in data["instances"]:
        turns = []
        for session in ex["sessions"]:
            for turn in session:
                role = turn.get("role", "user")
                content = turn.get("content", "")
                turns.append(f"{role}: {content}")
        scenarios.append(
            {
                "id": ex.get("question_id", "?"),
                "conversation": turns,
                "qa": [
                    {"question": ex["question"], "answer": ex["answer"]}
                ],
            }
        )
    return scenarios


def load_scenarios(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "instances" in data:
        return _from_instances(data)
    if "conversation" in data and "qa" in data:
        return [
            {
                "id": "sample",
                "conversation": data["conversation"],
                "qa": data["qa"],
            }
        ]
    raise ValueError(f"{path} 既不是 instances 也不是 conversation+qa 格式")


def resolve_input() -> tuple[list[dict], str]:
    data_dir = REPO_ROOT / "data"
    for name in ("longmemeval_subset.json", "sample_input.json"):
        path = data_dir / name
        if path.exists():
            return load_scenarios(path), name
    raise FileNotFoundError(
        "data/ 下没有可用输入文件，请先放入 longmemeval_subset.json 或 sample_input.json"
    )
