"""实验指标的统一定义与校验。

所有实验必须用 save_metrics 落盘，字段格式与口径保持一致，
这样"自己检查自己"才有客观依据。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

REQUIRED_FIELDS = {
    "experiment": str,
    "baseline": bool,
    "compared_to": str,
    "build_tokens": int,
    "query_tokens": int,
    "precision": float,
    "llm_calls_build": int,
    "llm_calls_query": int,
    "notes": str,
}


@dataclass
class Metrics:
    experiment: str
    baseline: bool
    compared_to: str
    build_tokens: int
    query_tokens: int
    precision: float
    llm_calls_build: int
    llm_calls_query: int
    notes: str = ""


def validate(data: dict) -> list[str]:
    """返回错误列表；空列表表示通过。"""
    errors: list[str] = []
    for key, typ in REQUIRED_FIELDS.items():
        if key not in data:
            errors.append(f"缺少字段 {key}")
        elif not isinstance(data[key], typ):
            errors.append(f"字段 {key} 类型应为 {typ.__name__}")

    for key in ("build_tokens", "query_tokens", "llm_calls_build", "llm_calls_query"):
        if isinstance(data.get(key), int) and data[key] < 0:
            errors.append(f"字段 {key} 不能为负")

    if isinstance(data.get("precision"), (int, float)):
        if not (0 <= data["precision"] <= 100):
            errors.append("precision 应在 0-100")

    if isinstance(data.get("baseline"), bool):
        if data["baseline"] and data.get("compared_to"):
            errors.append("baseline 不应填写 compared_to")
        if not data["baseline"] and not data.get("compared_to"):
            errors.append("非 baseline 实验必须指定 compared_to")

    return errors


def save_metrics(path: str | Path, metrics: Metrics) -> None:
    data = asdict(metrics)
    errors = validate(data)
    if errors:
        raise ValueError("指标不合法: " + "; ".join(errors))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_metrics(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
