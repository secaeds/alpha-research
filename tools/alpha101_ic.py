"""计算 Alpha101 单因子在指定特征缓存上的逐日 Rank IC。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RUN = Path("results/ml_study/alpha101_2023")


def main() -> None:
    features = pd.read_parquet(RUN / "features.parquet")
    names = [entry["name"] for entry in json.loads((RUN / "alpha101.json").read_text(encoding="utf-8"))]
    rows = []
    for name in names:
        frame = features[["trade_date", name, "label"]].dropna()
        if len(frame) < 1000:
            continue
        daily = frame.groupby("trade_date").apply(
            lambda day: day[name].corr(day.label, method="spearman") if len(day) >= 20 else np.nan,
            include_groups=False,
        ).dropna()
        if len(daily) < 20:
            continue
        std = daily.std()
        rows.append(dict(
            factor=name, ic_mean=daily.mean(), ic_std=std,
            icir=daily.mean() / std if std > 0 else np.nan,
            pos_rate=(daily > 0).mean(), days=len(daily),
            coverage=len(frame) / len(features),
        ))
    result = pd.DataFrame(rows).sort_values("ic_mean", ascending=False)
    result.to_csv(RUN / "factor_ic.csv", index=False)
    print(f"factors={len(result)}")
    print("\nIC 最高:")
    print(result.head(15).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nIC 最低:")
    print(result.tail(10).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\n|IC|>0.01 的因子数: {(result.ic_mean.abs() > 0.01).sum()}")


if __name__ == "__main__":
    main()
