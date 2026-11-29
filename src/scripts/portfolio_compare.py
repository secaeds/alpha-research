"""组合构建对照实验：行业配额、换手控制与凸优化权重。

复用八模型排序信号，只改组合端，比较各操作及其组合的增益。
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.engine import run_backtests
from src.backtest.portfolio_strategies import ConstrainedTopkStrategy, MeanVarianceWeightStrategy
from src.config import load_config
from src.data.research_panel import (
    CSI500_INPUTS as INPUTS, ROOT, load_market_calendar, parse_dates, prepare_test_panel,
)
from src.factors.neutralization import align_industry_history

DEFAULT_PREDICTIONS = ROOT / "results/ml_study/daily_pair_equal_20261129_114927_223710/predictions.parquet"

EXPERIMENTS = [
    # 名称, 类型, 参数
    ("baseline", "topk", dict(n_drop=5, quota=False, buffer=0.0)),
    ("industry", "topk", dict(n_drop=5, quota=True, buffer=0.0)),
    ("l1_drop2", "topk", dict(n_drop=2, quota=False, buffer=0.0)),
    ("l2_buffer", "topk", dict(n_drop=5, quota=False, buffer=0.5)),
    ("l2_buffer3", "topk", dict(n_drop=5, quota=False, buffer=3.0)),
    ("l2_hold5", "topk", dict(n_drop=5, quota=False, buffer=0.0, hold_thresh=5)),
    ("industry_l1", "topk", dict(n_drop=2, quota=True, buffer=0.0)),
    ("industry_l2", "topk", dict(n_drop=5, quota=True, buffer=3.0)),
    ("l1_l2", "topk", dict(n_drop=2, quota=False, buffer=3.0)),
    ("industry_l1_l2", "topk", dict(n_drop=2, quota=True, buffer=3.0)),
    ("optimizer", "optimizer", dict(industry_dev=0.03, turnover_penalty=5e-4, turnover_limit=0.1)),
    ("optimizer_industry", "optimizer", dict(industry_dev=0.03, turnover_penalty=0.0, turnover_limit=0.1)),
    ("optimizer_turnover", "optimizer", dict(industry_dev=None, turnover_penalty=2e-3, turnover_limit=0.1)),
]


def build_context(dates: pd.DatetimeIndex, tickers: pd.Index) -> tuple[pd.Series, pd.Series, pd.Series]:
    """准备逐日行业、流通市值和日收益方差。"""
    keys = pd.MultiIndex.from_product([dates, tickers], names=["trade_date", "ticker"]).to_frame(index=False)
    history = pd.read_parquet(INPUTS["industries"])
    industry = align_industry_history(keys.assign(index=range(len(keys))), history)
    industry.index = pd.MultiIndex.from_frame(keys[["trade_date", "ticker"]])
    industry = industry.dropna()

    caps = pd.read_parquet(INPUTS["caps"], columns=["trade_date", "ts_code", "circ_mv"])
    caps["trade_date"] = parse_dates(caps.trade_date)
    caps = caps.rename(columns={"ts_code": "ticker"}).set_index(["trade_date", "ticker"])["circ_mv"]
    caps = caps[caps.index.get_level_values(0).isin(dates)]

    prices = pd.read_parquet(INPUTS["prices"], columns=["ticker", "trade_date", "close", "adj_factor"])
    prices["trade_date"] = parse_dates(prices.trade_date)
    prices = prices[prices.trade_date.between(dates[0] - pd.Timedelta(days=120), dates[-1])]
    # 前复权的锚点不影响收益率，直接用原始收盘乘复权因子。
    prices["close_adj"] = prices["close"] * prices["adj_factor"]
    wide = prices.pivot(index="trade_date", columns="ticker", values="close_adj")
    variance = wide.pct_change(fill_method=None).rolling(60, min_periods=20).var().stack(future_stack=True).rename("variance")
    variance.index = variance.index.set_names(["trade_date", "ticker"])
    return industry, caps, variance


def load_scores(path: Path, dates: pd.DatetimeIndex, name: str, split: str = "test") -> pd.DataFrame:
    """读取八模型等权信号并截到指定区间。"""
    frame = pd.read_parquet(path, columns=["trade_date", "ticker", "blend_equal", "split"])
    frame = frame.loc[frame.split.eq(split), ["trade_date", "ticker", "blend_equal"]].copy()
    frame["trade_date"] = pd.to_datetime(frame.trade_date)
    frame = frame[frame.trade_date.isin(dates)]
    if frame.empty:
        raise ValueError("测试期没有可用预测")
    return frame.rename(columns={"blend_equal": name})


def run_one(name: str, kind: str, params: dict, config: dict, dates: pd.DatetimeIndex,
            panel, scores: pd.DataFrame, industry, caps, variance, out: Path) -> None:
    """跑一组组合构建实验并写入 out。"""
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(config, n_drop=params.get("n_drop", config["n_drop"]))
    topk = config["topk"]
    threshold = config.get("limit_threshold")

    if kind == "topk":
        def builder(_name, signal):
            return ConstrainedTopkStrategy(
                signal=signal, topk=topk, n_drop=cfg["n_drop"], industry=industry, caps=caps,
                quota=params["quota"], hold_buffer=params["buffer"],
                hold_thresh=params.get("hold_thresh", 1),
                forbid_all_trade_at_limit=threshold is not None,
                method_sell="bottom" if cfg["n_drop"] else "random",
            )
        engine = "qlib.TopkDropoutStrategy+constraints"
    else:
        def builder(_name, signal):
            return MeanVarianceWeightStrategy(
                signal=signal, industry=industry, caps=caps, variance=variance,
                topk=config["topk"], risk_aversion=params.get("risk_aversion", 5.0),
                industry_dev=params["industry_dev"], turnover_penalty=params["turnover_penalty"],
                turnover_limit=params.get("turnover_limit"), max_weight=params.get("max_weight", 0.04),
            )
        engine = "qlib.WeightStrategyBase+cvxpy"

    run_backtests(INPUTS, cfg, dates, scores, panel, out, strategies=(name,),
                  strategy_builder=builder, engine_name=engine)
    print(f"PORTFOLIO_DONE {name}", flush=True)


def annual_metrics(root: Path, names: list[str]) -> pd.DataFrame:
    """从各组账本计算分年绩效。"""
    from src.backtest.portfolio import load_benchmark_returns, performance

    rows = []
    benchmark = load_benchmark_returns(INPUTS["benchmark"], None)
    for name in names:
        ledger_path = root / name / "ledger.parquet"
        if not ledger_path.is_file():
            continue
        ledger = pd.read_parquet(ledger_path)
        ledger["trade_date"] = pd.to_datetime(ledger.trade_date)
        for year, part in ledger.groupby(ledger.trade_date.dt.year):
            if len(part) < 20:
                continue
            part = part.copy()
            # 用年度内的日收益重建净值，避免年度收益显示成全期累计。
            part["nav"] = (1 + part.daily_return).cumprod()
            rows.append(dict(strategy=name, year=int(year), period="year",
                             **performance(part, benchmark)))
    return pd.DataFrame(rows)


def summarize(root: Path, names: list[str]) -> None:
    """汇总全期与分年指标。"""
    full = []
    for name in names:
        path = root / name / "portfolio_metrics.csv"
        if path.is_file():
            full.append(pd.read_csv(path))
    pd.concat(full, ignore_index=True).to_csv(root / "summary.csv", index=False)
    annual = annual_metrics(root, names)
    if not annual.empty:
        annual.to_csv(root / "annual_summary.csv", index=False)
    print(f"SUMMARY_DONE {root}", flush=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--only", nargs="*", default=None, help="只跑指定实验名")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    config = load_config(args.config) if args.config else load_config()
    market = load_market_calendar(INPUTS["calendar"])
    panel, dates = prepare_test_panel(config, market)
    reference = pd.read_parquet(args.predictions, columns=["ticker"])
    tickers = pd.Index(sorted(reference.ticker.unique()))
    industry, caps, variance = build_context(dates, tickers)
    out = args.out or ROOT / "results/portfolio_study" / datetime.now().strftime("%Y%m%d_%H%M%S")

    selected = [e for e in EXPERIMENTS if args.only is None or e[0] in args.only]
    for name, kind, params in selected:
        scores = load_scores(args.predictions, dates, name)
        run_one(name, kind, params, config, dates, panel, scores, industry, caps, variance, out / name)
    summarize(out, [e[0] for e in selected])


if __name__ == "__main__":
    main()
