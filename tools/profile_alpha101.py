"""对单个 Alpha101 区间做性能剖析。"""
import cProfile
import pstats

import pandas as pd

from src.data.research_panel import CSI500_INPUTS as I, prepare_membership, prepare_panel
from src.factors.alpha101 import alpha101_batches


def main() -> None:
    daily = pd.read_parquet(I["prices"])
    daily["trade_date"] = pd.to_datetime(daily.trade_date)
    daily = daily[daily.trade_date.between("2013-09-01", "2014-04-01")]
    dates = pd.DatetimeIndex(sorted(daily.trade_date.unique()))
    panel = prepare_panel(daily, dates)
    members = prepare_membership(pd.read_parquet(I["membership"]))
    members = members[members.trade_date.between("2014-02-01", "2014-03-31")]
    keys = members[["trade_date", "ticker"]].drop_duplicates()
    profile = cProfile.Profile()
    profile.enable()
    next(alpha101_batches(panel, keys))
    profile.disable()
    profile.dump_stats("logs/alpha101_profile.out")
    stats = pstats.Stats(profile)
    stats.sort_stats("cumtime").print_stats(25)


if __name__ == "__main__":
    main()
