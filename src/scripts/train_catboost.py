"""独立训练四个 CatBoost 排序器，每日排名百分位等权融合。"""
import argparse

import numpy as np
import pandas as pd


def group_ids(sizes) -> np.ndarray:
    """把 LightGBM 的每组行数展开成 CatBoost 要求的逐行组号。"""
    return np.repeat(np.arange(len(sizes)), sizes)


def catboost_params(params: dict, cfg: dict) -> dict:
    """转换为 CatBoost 参数名，补上轮数、早停和线程设置。"""
    ignored = {"label_gain", "seed", "num_leaves", "objective", "metric", "eval_at",
               "lambdarank_truncation_level", "bagging_freq", "feature_fraction",
               "bagging_fraction", "subsample_freq", "max_depth"}
    result = {key: value for key, value in params.items() if key not in ignored}
    result.setdefault("iterations", cfg["num_boost_round"])
    result.setdefault("random_seed", params.get("seed", cfg["seed"]))
    result.setdefault("thread_count", 16)
    result.setdefault("verbose", 0)
    result["allow_writing_files"] = False
    return result


def fit_cat_ranker(blocks, gains, params: dict, cfg: dict, directory):
    """按独立早停期 NDCG 训练一个 CatBoost 排序器，保存模型与曲线。"""
    from catboost import CatBoostRanker, Pool

    train_x, train_grade, train_sizes = blocks[0]
    valid_x, valid_grade, valid_sizes = blocks[-1]
    table = np.asarray(gains)
    train_pool = Pool(train_x, label=table[train_grade], group_id=group_ids(train_sizes))
    valid_pool = Pool(valid_x, label=table[valid_grade], group_id=group_ids(valid_sizes))
    settings = catboost_params(params, cfg)
    model = CatBoostRanker(**settings)
    model.fit(train_pool, eval_set=valid_pool, use_best_model=True,
              early_stopping_rounds=cfg["early_stopping_rounds"])
    history = model.get_evals_result()
    valid = history.get("validation") or {}
    # CatBoost 1.2 给评估指标追加 type=Base 后缀，按 top=k 找到实际键名。
    metric = next((key for key in valid if "top=" in key), next(iter(valid), None))
    curve = pd.DataFrame({"validation": valid[metric]})
    curve.index = pd.RangeIndex(1, len(curve) + 1, name="iteration")
    curve.to_csv(directory / "training_ndcg.csv")
    model.save_model(str(directory / "model.cbm"))
    print(f"{directory.name} 最佳轮数 {model.get_best_iteration()}，"
          f"早停 {metric}={curve.validation.max():.6f}", flush=True)
    return model


def main(argv=None):
    """12 模型入口：LightGBM、XGBoost、CatBoost 各四个排序器等权。"""
    from src.ml.tree_experiment import model_arguments, model_run

    parser = argparse.ArgumentParser(description=main.__doc__)
    model_arguments(parser)
    model_run(parser.parse_args(argv), ("lightgbm", "xgboost", "catboost"))


if __name__ == "__main__":
    main()
