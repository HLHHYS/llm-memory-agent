"""从下载的全量 LongMemEval-S 中按题型分层取实例，转成实验输入格式。

用法（在仓库根目录）：
    python data/convert_longmemeval.py

环境变量：
    PER_TYPE   每题型最多取几个（默认 3）
    MAX_TOTAL  总实例数上限（默认 20）

抽取是确定性的（按文件顺序取每类前 N 个），保证可复现。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def main() -> None:
    src = Path("data/longmemeval_s_cleaned.json")
    if not src.exists():
        print("先运行：python data/fetch_longmemeval.py 下载数据")
        sys.exit(1)

    per_type = int(os.getenv("PER_TYPE", "3"))
    max_total = int(os.getenv("MAX_TOTAL", "20"))

    data = json.loads(src.read_text(encoding="utf-8"))
    by_type: dict[str, list[dict]] = {}
    for ex in data:
        if str(ex.get("question_id", "")).endswith("_abs"):
            continue  # 跳过 abstention 类问题
        qtype = ex.get("question_type", "unknown")
        if len(by_type.setdefault(qtype, [])) < per_type:
            by_type[qtype].append(ex)

    picked: list[dict] = []
    for qtype in sorted(by_type):
        for ex in by_type[qtype]:
            if len(picked) >= max_total:
                break
            picked.append(
                {
                    "question_id": ex["question_id"],
                    "question_type": ex["question_type"],
                    "question": ex["question"],
                    "answer": ex["answer"],
                    "sessions": ex["haystack_sessions"],
                }
            )
        if len(picked) >= max_total:
            break

    out = Path("data/longmemeval_subset.json")
    out.write_text(
        json.dumps({"instances": picked}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"已选取 {len(picked)} 个实例，保存到 {out}")
    for p in picked:
        turns = sum(len(s) for s in p["sessions"])
        print(
            f"  - {p['question_id']} [{p['question_type']}] "
            f"会话 {len(p['sessions'])} 个 / 轮数 {turns}"
        )


if __name__ == "__main__":
    main()
