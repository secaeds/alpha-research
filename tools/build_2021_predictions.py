"""用已训练的八模型生成 2021 年验证期预测。

模型文件保存在实验目录的 lightgbm/ 和 xgboost/ 下，不需要重新训练。
"""
import json
from pathlib import Path

import pandas as pd

from src.data.research_panel import ROOT
from src.ml.dataset import alpha158_columns
from src.ml.rank_validation import BASES, equal_ranks, read_period
from src.ml.tuning import frozen_scores

RUN = ROOT / "results/ml_study/daily_pair_equal_20261129_114927_223710"


def main() -> None:
    cfg = json.loads((RUN / "config.json").read_text(encoding="utf-8"))
    source = Path(cfg["feature_source"])
    features = alpha158_columns(source)
    frame = read_period(source, ["2021-01-01", "2021-12-31"], cfg)
    scores = frame[["trade_date", "ticker", "label", "label_end_date", "evaluable", "grade"]].copy()
    for family in ("lightgbm", "xgboost"):
        raw = frozen_scores(RUN, family, cfg[family], frame[features])
        prefix = "" if family == "lightgbm" else "xgb_"
        names = [prefix + target for target in BASES]
        scores = scores.join(raw.add_prefix(prefix))
        scores["equal" if family == "lightgbm" else "xgb_equal"] = equal_ranks(scores, names)
    scores["blend_equal"] = (scores.equal + scores.xgb_equal) / 2
    scores["split"] = "validation"
    scores.to_parquet(RUN / "predictions_2021.parquet", index=False)
    print(f"rows={len(scores)} dates={scores.trade_date.nunique()} "
          f"{scores.trade_date.min()} -> {scores.trade_date.max()}")


if __name__ == "__main__":
    main()
