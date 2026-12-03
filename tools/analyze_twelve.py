"""拆解八模型与十二模型各家族在验证和测试期的 IC 与 NDCG 损失。"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.ml.rank_validation import BASES, validation_loss

RUNS = {
    "八模型": Path("results/ml_study/daily_pair_equal_20261129_114927_223710"),
    "十二模型": Path("results/ml_study/daily_twelve_equal_20261203_114456_539861"),
}
NAMES = ["equal", "xgb_equal", "cat_equal", "blend_equal"]


def rank_ic_by_day(frame, score):
    daily = []
    for day, group in frame.groupby("trade_date", sort=False):
        valid = group[[score, "label"]].dropna()
        if len(valid) >= 20:
            daily.append(valid[score].corr(valid.label, method="spearman"))
    return pd.Series(daily)


for label, run in RUNS.items():
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    pred = pd.read_parquet(run / "predictions.parquet")
    print(f"\n=== {label} ===")
    for split in ("validation", "test"):
        part = pred.loc[pred.split.eq(split) & pred.evaluable]
        gains = {name: cfg["label_gains"][name] for name in BASES}
        for name in NAMES:
            if name not in part:
                continue
            ic = rank_ic_by_day(part, name)
            loss = validation_loss(part, part[name], gains, cfg["topk"]).loss.mean()
            print(f"{split:10s} {name:12s} 日均RankIC={ic.mean():.4f} ICIR={ic.mean()/ic.std(ddof=1):.3f} "
                  f"NDCG损失={loss:.5f}")
