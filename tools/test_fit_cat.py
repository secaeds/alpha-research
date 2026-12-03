"""端到端验证 fit_cat_ranker 与 frozen_scores 的目录、曲线和加载。"""
import json, tempfile
from pathlib import Path
import numpy as np
from src.config import load_config
from src.ml.dataset import alpha158_columns
from src.ml.rank_validation import read_period, BASES
from src.ml.tuning import frozen_scores, candidate_id
from src.scripts.train_catboost import fit_cat_ranker

settings = load_config(Path("configs/research.json"))
base = json.loads(Path("results/ml_study/daily_pair_equal_20261129_114927_223710/config.json").read_text(encoding="utf-8"))
source = Path(base["feature_source"])
features = alpha158_columns(source)
train = read_period(source, ["2021-01-01", "2021-12-31"], base)
valid = read_period(source, ["2022-01-01", "2022-12-31"], base)
train = train.loc[train.evaluable].sort_values(["trade_date", "ticker"])
valid = valid.loc[valid.evaluable].sort_values(["trade_date", "ticker"])
blocks = [(train[features], train.grade.to_numpy(dtype=int), train.groupby("trade_date").size().to_numpy()),
          (valid[features], valid.grade.to_numpy(dtype=int), valid.groupby("trade_date").size().to_numpy())]
cfg = {"num_boost_round": 30, "early_stopping_rounds": 10, "seed": 158, "topk": 50}
params = dict(settings["catboost"], seed=158, iterations=30)

with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp)
    directory = out / "catboost" / candidate_id(params) / "top50"
    directory.mkdir(parents=True)
    model = fit_cat_ranker(blocks, settings["four_model_targets"]["top50"], params, cfg, directory)
    print("曲线行数", len(__import__("pandas").read_csv(directory / "training_ndcg.csv")))
    raw = frozen_scores(out, "catboost", params, valid[features].head(500), targets=("top50",))
    print("frozen 预测", raw.shape, float(raw.top50.iloc[0]), "NaN?", bool(raw.isna().any().any()))
