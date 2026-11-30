"""预览数据集：打印摘要与单个实例。

用法（在仓库根目录）：
    python data/preview_data.py           # 预览 15 实例子集
    python data/preview_data.py --full    # 预览全量第 0 个实例
    python data/preview_data.py 2         # 预览子集第 2 个实例
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def show_instance(ex: dict, index: int) -> None:
    print(f"===== 实例 {index} =====")
    print("question_id:", ex.get("question_id"))
    print("question_type:", ex.get("question_type"))
    print("question:", ex.get("question"))
    print("answer:", ex.get("answer"))
    sessions = ex.get("sessions") or ex.get("haystack_sessions", [])
    print(f"会话数: {len(sessions)}  总轮数: {sum(len(s) for s in sessions)}")
    shown = 0
    for si, sess in enumerate(sessions):
        for turn in sess:
            if shown < 3 or turn.get("has_answer"):
                role = turn.get("role")
                content = str(turn.get("content", ""))[:120]
                mark = "  <== 证据" if turn.get("has_answer") else ""
                print(f"  [{si}] {role}: {content}{mark}")
                shown += 1
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="预览 LongMemEval 数据")
    parser.add_argument("index", nargs="?", type=int, default=0, help="要展示的实例下标")
    parser.add_argument("--full", action="store_true", help="读取全量 longmemeval_s_cleaned.json")
    args = parser.parse_args()

    path = Path("data/longmemeval_s_cleaned.json" if args.full else "data/longmemeval_subset.json")
    if not path.exists():
        print(f"找不到 {path}，请先运行 data/fetch_longmemeval.py 与 data/convert_longmemeval.py")
        return

    data = load(path)
    instances = data if isinstance(data, list) else data.get("instances", [])
    print(f"文件: {path}")
    print(f"实例总数: {len(instances)}")
    print("题型分布:", dict(Counter(e.get("question_type") for e in instances)))
    print()
    show_instance(instances[args.index], args.index)


if __name__ == "__main__":
    main()
