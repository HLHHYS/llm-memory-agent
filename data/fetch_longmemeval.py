"""下载 LongMemEval 的一个小子集，保存为原始 JSON，供后续转换。

用法（需要联网，在仓库根目录）：
    python data/fetch_longmemeval.py

若提示缺少 datasets，先执行：pip install datasets

注意：不同版本字段名可能不同，脚本会打印首个样本的字段，
我们据此再写 data/convert_longmemeval.py 转成 conversation+qa 格式。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

DATASET_ID = "xiaowu0162/longmemeval"
N_SAMPLES = 2


def main() -> None:
    try:
        from datasets import load_dataset
    except ImportError:
        print("请先安装：pip install datasets")
        sys.exit(1)

    ds = load_dataset(DATASET_ID, split="train")
    subset = list(ds.select(range(min(N_SAMPLES, len(ds)))))
    out = Path("data/longmemeval_raw.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(subset, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"已保存 {len(subset)} 条到 {out}")
    if subset:
        print("首个样本字段：", list(subset[0].keys()))
    print("下一步：根据字段写 data/convert_longmemeval.py，转成 conversation+qa 格式。")


if __name__ == "__main__":
    main()
