"""L2 缓冲与最小持有天数的验证集扫描。

只在验证期选参，测试期留作最终检验。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.data.research_panel import CSI500_INPUTS as INPUTS, ROOT, load_market_calendar, prepare_test_panel
from src.scripts.portfolio_compare import (
    DEFAULT_PREDICTIONS, build_context, run_one, summarize,
)


def merged_scores(paths: list[Path], dates: pd.DatetimeIndex, name: str, split: str) -> pd.DataFrame:
    """合并 2021 与 2022 两个预测文件，按股票日去重。"""
    frames = []
    for path in paths:
        frame = pd.read_parquet(path, columns=["trade_date", "ticker", "blend_equal", "split"])
        frame = frame.loc[frame.split.eq(split), ["trade_date", "ticker", "blend_equal"]].copy()
        frame["trade_date"] = pd.to_datetime(frame.trade_date)
        frames.append(frame[frame.trade_date.isin(dates)])
    merged = pd.concat(frames, ignore_index=True).drop_duplicates(["trade_date", "ticker"])
    return merged.rename(columns={"blend_equal": name})


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    parser.add_argument("--buffers", nargs="*", type=float, default=[0, 1, 2, 3, 4, 6, 8])
    parser.add_argument("--holds", nargs="*", type=int, default=[1, 3, 5, 10, 20])
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    config = load_config()
    market = load_market_calendar(INPUTS["calendar"])
    panel, _ = prepare_test_panel(config, market, split=args.split)
    paths = [args.predictions]
    extra = args.predictions.parent / "predictions_2021.parquet"
    if extra.is_file():
        paths.append(extra)
    reference = pd.concat([pd.read_parquet(path, columns=["trade_date", "ticker", "split"]) for path in paths],
                          ignore_index=True)
    reference = reference.loc[reference.split.eq(args.split)]
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(reference.trade_date).unique()))
    tickers = pd.Index(sorted(reference.ticker.unique()))
    industry, caps, variance = build_context(dates, tickers)
    out = args.out or ROOT / "results/portfolio_study" / f"sweep_{args.split}"

    experiments = [("baseline", dict(n_drop=5, quota=False, buffer=0.0, hold_thresh=1))]
    experiments += [(f"buffer_{value:g}", dict(n_drop=5, quota=False, buffer=value, hold_thresh=1))
                    for value in args.buffers]
    experiments += [(f"hold_{value}", dict(n_drop=5, quota=False, buffer=0.0, hold_thresh=value))
                    for value in args.holds]

    for name, params in experiments:
        scores = merged_scores(paths, dates, name, args.split)
        run_one(name, "topk", params, config, dates, panel, scores, industry, caps, variance, out / name)
    summarize(out, [name for name, _ in experiments])


if __name__ == "__main__":
    main()
