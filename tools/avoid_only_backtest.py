"""用八模型归档预测快速回测 avoid-only 两目标融合。"""
import json
from pathlib import Path

import pandas as pd

from src.backtest.engine import evaluate_signals

RUN = Path("results/ml_study/daily_pair_equal_20261129_114927_223710")
cfg = json.loads((RUN / "config.json").read_text(encoding="utf-8"))
pred = pd.read_parquet(RUN / "predictions.parquet")
for prefix, name in (("", "lgb"), ("xgb_", "xgb")):
    columns = [prefix + "avoid50", prefix + "avoid100"]
    pred[f"avoid_{name}"] = pred.groupby("trade_date")[columns].rank(pct=True).mean(axis=1)
pred["avoid_equal"] = (pred.avoid_lgb + pred.avoid_xgb) / 2
out = RUN / "avoid_only"
out.mkdir(exist_ok=True)
evaluate_signals(pred, cfg, out, ("avoid_equal",))
print("DONE", out)
