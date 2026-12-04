"""用去冗余后的因子列表生成新的特征缓存目录。"""
import argparse
import json
from pathlib import Path

import pandas as pd

SOURCE = Path("results/ml_study/alpha158_features_daily")
TARGET = Path("results/ml_study/alpha158_features_dedup")
SELECTED = Path("results/ml_study/alpha158_dedup/selected.json")
LABELS = ["ticker", "trade_date", "source_snapshot_date", "feature_date",
          "label_start_date", "label_end_date", "label"]


def main() -> None:
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--selected", type=Path, default=SELECTED)
    parser.add_argument("--target", type=Path, default=TARGET)
    args = parser.parse_args()
    selected = json.loads(args.selected.read_text(encoding="utf-8"))
    spec = json.loads((SOURCE / "alpha158.json").read_text(encoding="utf-8"))
    chosen = [entry for entry in spec if entry["name"] in set(selected)]
    if [entry["name"] for entry in chosen] != selected:
        raise ValueError("筛选列表与原始特征定义顺序不一致")
    target = args.target
    target.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(SOURCE / "features.parquet", columns=[*LABELS, *selected])
    frame.to_parquet(target / "features.parquet", index=False)
    (target / "alpha158.json").write_text(json.dumps(chosen, indent=2) + "\n", encoding="utf-8")
    for name in ("feature_audit.json", "alpha158_audit.json"):
        source = SOURCE / name
        if source.is_file():
            data = json.loads(source.read_text(encoding="utf-8"))
            data["feature_count"] = len(selected)
            data["deduplicated_from"] = str(SOURCE)
            (target / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"rows={len(frame)} features={len(selected)} -> {target}")


if __name__ == "__main__":
    main()
