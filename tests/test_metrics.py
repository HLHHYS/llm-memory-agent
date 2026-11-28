import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from metrics import Metrics, load_metrics, save_metrics, validate  # noqa: E402


def make_baseline() -> Metrics:
    return Metrics(
        experiment="exp0-baseline",
        baseline=True,
        compared_to="",
        build_tokens=1000,
        query_tokens=200,
        precision=85.0,
        llm_calls_build=10,
        llm_calls_query=2,
    )


def test_valid_baseline_metrics():
    assert validate(asdict(make_baseline())) == []


def test_missing_field_detected():
    assert any("缺少字段" in e for e in validate({"experiment": "x"}))


def test_negative_tokens_detected():
    m = make_baseline()
    m.build_tokens = -1
    assert any("不能为负" in e for e in validate(asdict(m)))


def test_non_baseline_requires_compared_to():
    m = Metrics(
        experiment="e1",
        baseline=False,
        compared_to="",
        build_tokens=10,
        query_tokens=10,
        precision=80.0,
        llm_calls_build=1,
        llm_calls_query=1,
    )
    assert any("compared_to" in e for e in validate(asdict(m)))


def test_save_and_load_roundtrip(tmp_path):
    m = make_baseline()
    p = tmp_path / "metrics.json"
    save_metrics(p, m)
    assert load_metrics(p)["experiment"] == "exp0-baseline"


def test_scan_experiment_metrics():
    exp_dir = ROOT / "experiments"
    if not exp_dir.exists():
        return
    files = list(exp_dir.rglob("metrics.json"))
    if not files:
        return
    problems = []
    for f in files:
        errs = validate(json.loads(f.read_text(encoding="utf-8")))
        if errs:
            problems.append(f"{f}: {errs}")
    assert not problems, "\n".join(problems)
