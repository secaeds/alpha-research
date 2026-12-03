"""用 IC 最高的 Alpha101 因子等权合成信号，生成可回测的预测文件。"""
from pathlib import Path

import numpy as np
import pandas as pd

RUN = Path("results/ml_study/alpha101_2023")
TOP_N = 20


def main() -> None:
    features = pd.read_parquet(RUN / "features.parquet")
    ic = pd.read_csv(RUN / "factor_ic.csv").head(TOP_N)
    names = ic.factor.tolist()
    signs = dict(zip(ic.factor, np.sign(ic.ic_mean)))
    frame = features[["trade_date", "ticker", "label"] + names].copy()
    for name in names:
        values = frame.groupby("trade_date")[name]
        frame[name] = (frame[name] - values.transform("mean")) / values.transform("std").replace(0, np.nan)
    score = sum(frame[name].fillna(0) * signs[name] for name in names) / len(names)
    output = frame[["trade_date", "ticker", "label"]].copy()
    output["blend_equal"] = score
    output["split"] = "test"
    output.to_parquet(RUN / "predictions.parquet", index=False)
    print(f"rows={len(output)} dates={output.trade_date.nunique()} factors={len(names)}")
    print("top factors:", ", ".join(names[:8]))


if __name__ == "__main__":
    main()
