"""实测 CatBoost 排序接口、标签约束与单模型速度。"""
import json
import time
from pathlib import Path

import numpy as np
from catboost import CatBoostRanker, Pool

from src.ml.dataset import alpha158_columns
from src.ml.rank_validation import BASES, read_period

CFG_PATH = Path("results/ml_study/daily_pair_equal_20261129_114927_223710/config.json")


def main() -> None:
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    source = Path(cfg["feature_source"])
    features = alpha158_columns(source)
    print(f"特征数 {len(features)}")

    train = read_period(source, cfg["segments"]["train"], cfg)
    valid = read_period(source, cfg["early_stop_bounds"], cfg)
    train = train.loc[train.evaluable].sort_values(["trade_date", "ticker"])
    valid = valid.loc[valid.evaluable].sort_values(["trade_date", "ticker"])
    print(f"训练 {len(train)} 行 {train.trade_date.nunique()} 天，早停 {len(valid)} 行")

    gains = np.asarray(cfg["label_gains"]["top50"])[train.grade.to_numpy(dtype=int)]
    valid_gains = np.asarray(cfg["label_gains"]["top50"])[valid.grade.to_numpy(dtype=int)]

    # CatBoost group_id 是逐行组号，不是组大小。
    train_group = train.groupby("trade_date", sort=False).ngroup().to_numpy()
    valid_group = valid.groupby("trade_date", sort=False).ngroup().to_numpy()
    train_pool = Pool(train[features], label=gains, group_id=train_group)
    valid_pool = Pool(valid[features], label=valid_gains, group_id=valid_group)

    params = dict(
        loss_function="YetiRank",
        eval_metric="NDCG:top=50",
        iterations=100,
        learning_rate=0.05,
        depth=5,
        l2_leaf_reg=3.0,
        thread_count=16,
        verbose=10,
        random_seed=158,
        allow_writing_files=False,
    )
    model = CatBoostRanker(**params)
    start = time.time()
    model.fit(train_pool, eval_set=valid_pool, use_best_model=True, early_stopping_rounds=30)
    elapsed = time.time() - start
    print(f"100 轮耗时 {elapsed:.1f} 秒，best_iteration={model.get_best_iteration()}")

    pred = model.predict(valid[features])
    print("预测范围", float(pred.min()), float(pred.max()), "NaN?", bool(np.isnan(pred).any()))

    # 四个目标分别映射增益，验证标签可行。
    for target in BASES:
        g = np.asarray(cfg["label_gains"][target])[train.grade.to_numpy(dtype=int)]
        print(target, "增益取值", np.unique(g))


if __name__ == "__main__":
    main()
