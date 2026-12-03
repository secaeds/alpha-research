"""比较 CatBoost 三种排序损失在 top50 目标上的验证期 IC。"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from src.ml.dataset import alpha158_columns
from src.ml.rank_validation import read_period

BASE = Path("results/ml_study/daily_twelve_equal_20261203_114456_539861")
cfg = json.loads((BASE / "config.json").read_text(encoding="utf-8"))
source = Path(cfg["feature_source"])
features = alpha158_columns(source)
train = read_period(source, cfg["segments"]["train"], cfg)
valid = read_period(source, cfg["early_stop_bounds"], cfg)
test = read_period(source, cfg["segments"]["validation"], cfg)
train = train.loc[train.evaluable].sort_values(["trade_date", "ticker"])
valid = valid.loc[valid.evaluable].sort_values(["trade_date", "ticker"])
test = test.loc[test.evaluable].sort_values(["trade_date", "ticker"])
gains = np.asarray(cfg["label_gains"]["top50"])

train_pool = Pool(train[features], label=gains[train.grade.to_numpy(dtype=int)],
                  group_id=train.groupby("trade_date", sort=False).ngroup().to_numpy())
valid_pool = Pool(valid[features], label=gains[valid.grade.to_numpy(dtype=int)],
                  group_id=valid.groupby("trade_date", sort=False).ngroup().to_numpy())


def daily_ic(score):
    frame = test[["trade_date", "label"]].assign(score=score)
    rows = []
    for _, group in frame.groupby("trade_date", sort=False):
        valid_rows = group[["score", "label"]].dropna()
        if len(valid_rows) >= 20:
            rows.append(valid_rows.score.corr(valid_rows.label, method="spearman"))
    return pd.Series(rows)


for loss in ("YetiRank", "LambdaMart", "QueryRMSE"):
    kw = {"boosting_type": "Plain"} if loss == "LambdaMart" else {}
    params = dict(loss_function=loss, eval_metric="NDCG:top=50", iterations=300,
                  learning_rate=0.02554240953288225, depth=6, l2_leaf_reg=3.03,
                  random_strength=1.0, bootstrap_type="Bernoulli", subsample=0.8,
                  border_count=128, thread_count=16, verbose=0, random_seed=158,
                  allow_writing_files=False, **kw)
    start = time.time()
    model = CatBoostRanker(**params)
    model.fit(train_pool, eval_set=valid_pool, use_best_model=True, early_stopping_rounds=50)
    ic = daily_ic(model.predict(test[features]))
    print(f"{loss:14s} {time.time()-start:5.0f}s iter={model.get_best_iteration():4d} "
          f"验证IC={ic.mean():+.4f} ICIR={ic.mean()/ic.std(ddof=1):+.3f}", flush=True)
