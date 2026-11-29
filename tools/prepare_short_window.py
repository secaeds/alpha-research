"""把已下载数据裁剪为 2019 起的验证窗口，并重建逐日成员表。

原始日历另存为 trade_calender_full.parquet，可随时恢复。行情与成员只保留
Quanz 已导出的股票，避免 prepare_inputs 触发全量补采。
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from src.data.research_panel import CSI500_INPUTS, load_market_calendar
from src.data.universe_process import main as rebuild_membership


ROOT = Path(__file__).resolve().parents[1]
START = pd.Timestamp("2019-01-02")


def main() -> None:
    calendar_path = CSI500_INPUTS["calendar"]
    backup = calendar_path.with_name("trade_calender_full.parquet")
    calendar = load_market_calendar(calendar_path)
    if not backup.exists():
        shutil.copy2(calendar_path, backup)
    short = calendar[calendar >= START]
    frame = pd.DataFrame({"cal_date": short.strftime("%Y%m%d").astype("int64"), "is_open": 1})
    frame.to_parquet(calendar_path, index=False)
    print(f"日历 {len(short)} 个交易日，{short[0].date()} 至 {short[-1].date()}", flush=True)

    rebuild_membership()
    prices = pd.read_parquet(CSI500_INPUTS["prices"], columns=["ticker", "trade_date"])
    eligible = set(prices.ticker.unique())
    membership = pd.read_parquet(CSI500_INPUTS["membership"])
    membership["trade_date"] = pd.to_datetime(membership.trade_date)
    membership = membership.loc[membership.trade_date.ge(START) & membership.ticker.isin(eligible)]
    membership.to_parquet(CSI500_INPUTS["membership"], index=False)
    print(f"成员 {len(membership)} 行，{membership.ticker.nunique()} 只股票", flush=True)

    industry = CSI500_INPUTS["industries"]
    source = industry.with_name("industry_history.parquet")
    if not industry.exists() and source.exists():
        shutil.copy2(source, industry)
        print(f"行业历史已复制到 {industry}", flush=True)


if __name__ == "__main__":
    main()
