"""逐目标比较 LightGBM、XGBoost、CatBoost 的排序质量。"""
from pathlib import Path
import pandas as pd

RUN = Path("results/ml_study/daily_twelve_equal_20261203_114456_539861")
pred = pd.read_parquet(RUN / "predictions.parquet")


def rank_ic(score):
    daily = []
    for _, group in pred.loc[pred.split.eq("test") & pred.evaluable].groupby("trade_date", sort=False):
        valid = group[[score, "label"]].dropna()
        if len(valid) >= 20:
            daily.append(valid[score].corr(valid.label, method="spearman"))
    return pd.Series(daily)


for target in ("top50", "top100", "avoid50", "avoid100"):
    row = []
    for prefix, family in (("", "LGB"), ("xgb_", "XGB"), ("cat_", "Cat")):
        ic = rank_ic(prefix + target)
        row.append(f"{family}={ic.mean():+.4f}/{ic.mean()/ic.std(ddof=1):+.3f}")
    print(f"{target:8s} " + "  ".join(row))

for name in ("equal", "xgb_equal", "cat_equal", "blend_equal"):
    ic = rank_ic(name)
    print(f"{name:12s} {ic.mean():+.4f}  ICIR={ic.mean()/ic.std(ddof=1):+.3f}")
