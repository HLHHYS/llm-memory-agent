"""下载 LongMemEval 数据：先列出仓库文件，再直接下载合适的 JSON。

用法（在仓库根目录）：
    python data/fetch_longmemeval.py

若提示缺少 huggingface_hub，先执行：pip install huggingface_hub
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

REPO_ID = "xiaowu0162/longmemeval"


def main() -> None:
    try:
        from huggingface_hub import hf_hub_download, list_repo_files
    except ImportError:
        print("请先安装：pip install huggingface_hub")
        sys.exit(1)

    print(f"正在列出仓库 {REPO_ID} 的文件……")
    try:
        files = list(list_repo_files(REPO_ID, repo_type="dataset"))
    except Exception as exc:  # noqa: BLE001
        print(f"列出文件失败：{exc}")
        print("请把上面的报错发我，我换个数据源（比如 LoCoMo）。")
        sys.exit(1)

    print(f"仓库共有 {len(files)} 个文件，前 40 个：")
    for f in files[:40]:
        print("  -", f)

    json_files = [f for f in files if f.lower().endswith((".json", ".jsonl"))]
    print(f"其中 JSON/JSONL 文件 {len(json_files)} 个：")
    for f in json_files[:40]:
        print("  -", f)

    target = None
    for keyword in ("oracle", "longmemeval_s", "longmemeval-s", "single"):
        for f in json_files:
            if keyword in f.lower():
                target = f
                break
        if target:
            break
    if target is None and json_files:
        target = json_files[0]

    if target is None:
        print("没有找到 JSON 文件。把上面的完整文件列表发我，我据此改写脚本。")
        sys.exit(1)

    print(f"下载目标文件：{target}")
    local = hf_hub_download(REPO_ID, target, repo_type="dataset")
    out = Path("data/longmemeval_raw.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(local, out)
    print(f"已保存到：{out}")

    try:
        data = json.loads(Path(local).read_text(encoding="utf-8"))
        if isinstance(data, list):
            print(f"JSON 是列表，长度 {len(data)}")
            if data and isinstance(data[0], dict):
                print("首个元素字段：", list(data[0].keys()))
        elif isinstance(data, dict):
            print("JSON 是字典，顶层字段：", list(data.keys()))
    except Exception as exc:  # noqa: BLE001
        print(f"直接读 JSON 失败（可能实际是 JSONL）：{exc}")
        print("把上面的文件列表发我，我来写对应的解析。")


if __name__ == "__main__":
    main()
