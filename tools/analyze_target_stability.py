"""检查四目标在各区间后半段的方向是否稳定。"""
from pathlib import Path
import pandas as pd

RUN = Path("results/ml_study/daily_pair_equal_20261129_114927_223710")
pred = pd.read_parquet(RUN / "predictions.parquet")
targets = [("", "LGB"), ("xgb_", "XGB")]

def rank_ic(frame, score):
    daily = []
    for _, group in frame.groupby("trade_date", sort=False):
        valid = group[[score, "label"]].dropna()
        if len(valid) >= 20:
            daily.append(valid[score].corr(valid.label, method="spearman"))
    return pd.Series(daily)

for split, bounds in (("validation", "2022"), ("test", "2023-2025")):
    part = pred.loc[pred.split.eq(split) & pred.evaluable]
    print(f"\n{split} {bounds}")
    for prefix, family in targets:
        cells = []
        for target in ("top50", "top100", "avoid50", "avoid100"):
            ic = rank_ic(part, prefix + target)
            cells.append(f"{target}={ic.mean():+.4f}")
        print(f"  {family}: " + "  ".join(cells))

# 仅 avoid 两目标的等权信号，在验证和测试期的 IC。
for split in ("validation", "test"):
    part = pred.loc[pred.split.eq(split) & pred.evaluable].copy()
    for prefix, family in targets:
        cols = [prefix + t for t in ("avoid50", "avoid100")]
        part[f"avoid_{family}"] = part.groupby("trade_date")[cols].rank(pct=True).mean(axis=1)
    part["avoid_all"] = (part.avoid_LGB + part.avoid_XGB) / 2
    ic = rank_ic(part, "avoid_all")
    print(f"{split} avoid-only 融合 RankIC={ic.mean():+.4f} ICIR={ic.mean()/ic.std(ddof=1):+.3f}")
