"""LongMemEval 主仓库里的 longmemeval_s/m/oracle 是子模块指针，
真正数据在这三个子仓库里。本脚本列出它们的文件，供后续精准下载。

用法（在仓库根目录）：
    python data/fetch_longmemeval.py
"""

from __future__ import annotations

import sys

SUBMODULE_REPOS = [
    "xiaowu0162/longmemeval_s",
    "xiaowu0162/longmemeval_m",
    "xiaowu0162/longmemeval_oracle",
]


def main() -> None:
    try:
        from huggingface_hub import list_repo_files
    except ImportError:
        print("请先安装：pip install huggingface_hub")
        sys.exit(1)

    for repo_id in SUBMODULE_REPOS:
        print(f"\n===== {repo_id} =====")
        try:
            files = list(list_repo_files(repo_id, repo_type="dataset"))
        except Exception as exc:  # noqa: BLE001
            print(f"  列出失败：{exc}")
            continue
        print(f"  共 {len(files)} 个文件")
        for f in files[:80]:
            print("  -", f)

    print("\n请把上面三个仓库的文件列表发我，我据此写下载+转换脚本。")


if __name__ == "__main__":
    main()
