"""下载 LongMemEval-S（cleaned 版）的单个 JSON 文件并打印结构。

用法（在仓库根目录）：
    python data/fetch_longmemeval.py

文件较大（数百 MB 量级），下载需要一些时间，请耐心等待。
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

REPO_ID = "xiaowu0162/longmemeval-cleaned"
FILENAME = "longmemeval_s_cleaned.json"


def main() -> None:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("请先安装：pip install huggingface_hub")
        sys.exit(1)

    print(f"正在下载 {REPO_ID}/{FILENAME}（文件较大，请耐心等待）……")
    local = hf_hub_download(REPO_ID, FILENAME, repo_type="dataset")
    out = Path("data/longmemeval_s_cleaned.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(local, out)
    print(f"已保存到 {out}（{out.stat().st_size / 1e6:.1f} MB）")

    data = json.loads(out.read_text(encoding="utf-8"))
    print(f"实例数量：{len(data)}")
    example = data[0]
    print("实例字段：", list(example.keys()))
    print("question_id:", example.get("question_id"))
    print("question_type:", example.get("question_type"))
    print("question:", str(example.get("question"))[:100])
    print("answer:", str(example.get("answer"))[:100])
    print("haystack 会话数：", len(example.get("haystack_sessions", [])))
    if example.get("haystack_sessions"):
        print("首个会话轮数：", len(example["haystack_sessions"][0]))
        print("首轮样例：", example["haystack_sessions"][0][0])


if __name__ == "__main__":
    main()
