"""在去冗余特征上用验证集（2022）扫描 LightGBM 关键参数。"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ml.dataset import alpha158_columns
from src.ml.rank_validation import BASES, equal_ranks, read_period, validation_loss
from src.ml.tree_experiment import scoring_inputs, train_candidate

RUN = Path("results/ml_study/daily_pair_dedup_113")
CANDIDATES = {
    "base": {},
    "leaves63": {"num_leaves": 63},
    "leaves255": {"num_leaves": 255},
    "ff07": {"feature_fraction": 0.7},
    "minleaf160": {"min_data_in_leaf": 160},
    "depth3": {"max_depth": 3},
    "depth7": {"max_depth": 7},
    "minleaf40": {"min_data_in_leaf": 40},
}


def main() -> None:
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--names", nargs="*", default=list(CANDIDATES))
    args = parser.parse_args()
    cfg = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    source = Path(cfg["feature_source"])
    features = alpha158_columns(source)
    blocks = scoring_inputs(cfg)
    valid = read_period(source, cfg["segments"]["validation"], cfg)
    matrix = valid[features]
    keys = valid[["trade_date", "ticker"]]
    previous = pd.read_parquet(args.run / "predictions.parquet")
    xgb = (previous.loc[previous.split.eq("validation"), ["trade_date", "ticker", "xgb_equal"]]
           .merge(keys, on=["trade_date", "ticker"], how="right", validate="one_to_one")
           .xgb_equal.to_numpy())
    rows = []
    for name in args.names:
        params = dict(cfg["lightgbm"], **CANDIDATES[name])
        start = time.time()
        pred = train_candidate(args.run, "lightgbm", params, cfg, blocks, [], matrix)
        equal = equal_ranks(pred.assign(trade_date=valid.trade_date), list(BASES))
        blend = (equal.to_numpy() + xgb) / 2
        loss = validation_loss(valid, pd.Series(blend, index=valid.index), cfg["label_gains"], cfg["topk"])
        rows.append(dict(name=name, loss=float(loss.loss.mean()), seconds=time.time() - start, **CANDIDATES[name]))
        pd.DataFrame(rows).to_csv(args.run / "tuning_grid.csv", index=False)
        print(f"{name}: loss={loss.loss.mean():.6f} ({time.time()-start:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
