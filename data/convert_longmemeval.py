"""从下载的全量 LongMemEval-S 中取 N 个实例，转成实验输入格式。

用法（在仓库根目录）：
    python data/convert_longmemeval.py

默认取 3 个非 abstention 实例；可用环境变量 SUBSET_N 覆盖。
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

    n = int(os.getenv("SUBSET_N", "3"))
    data = json.loads(src.read_text(encoding="utf-8"))
    picked = []
    for ex in data:
        if str(ex.get("question_id", "")).endswith("_abs"):
            continue  # 跳过 abstention 类问题
        picked.append(
            {
                "question_id": ex["question_id"],
                "question_type": ex["question_type"],
                "question": ex["question"],
                "answer": ex["answer"],
                "sessions": ex["haystack_sessions"],
            }
        )
        if len(picked) >= n:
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
