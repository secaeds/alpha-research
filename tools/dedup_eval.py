"""评估 113 因子下 feature_fraction=0.7 的测试期表现。"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.backtest.engine import evaluate_signals
from src.ml.dataset import alpha158_columns
from src.ml.rank_validation import BASES, equal_ranks, read_period
from src.ml.tuning import frozen_scores

RUN = Path("results/ml_study/daily_pair_dedup_113")
cfg = json.loads((RUN / "config.json").read_text(encoding="utf-8"))
source = Path(cfg["feature_source"])
features = alpha158_columns(source)
params = dict(cfg["lightgbm"], feature_fraction=0.7)
old = pd.read_parquet(RUN / "predictions.parquet", columns=["trade_date", "ticker", "split", "xgb_equal"])
parts = []
for split in ("validation", "test"):
    frame = read_period(source, cfg["segments"][split], cfg)
    scores = frame[["trade_date", "ticker", "label", "label_end_date", "evaluable", "grade"]].copy()
    raw = frozen_scores(RUN, "lightgbm", params, frame[features])
    scores = scores.join(raw.add_prefix("lgb_"))
    scores["lgb_equal"] = equal_ranks(scores, [f"lgb_{target}" for target in BASES])
    ref = old.loc[old.split.eq(split), ["trade_date", "ticker", "xgb_equal"]]
    scores = scores.merge(ref, on=["trade_date", "ticker"], how="left", validate="one_to_one")
    scores["blend_ff07"] = (scores.lgb_equal + scores.xgb_equal) / 2
    parts.append(scores.assign(split=split))
scores = pd.concat(parts, ignore_index=True)
out = RUN / "ff07_eval"
out.mkdir(exist_ok=True)
evaluate_signals(scores, cfg, out, ("blend_ff07",))
print("DONE", out)
