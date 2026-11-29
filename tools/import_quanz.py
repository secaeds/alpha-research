"""把 Quanz 的 DuckDB 历史数据导出为 alpha-research 的数据契约。

只读 Quanz 数据库，不修改原库。导出 2019 年起的中证500历史成分股行情、
复权因子与市值，供缩短训练期的验证实验使用。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = Path("C:/Users/zhenglize/Documents/ChatGPT/手搓量化/Quanz/data/quanz.duckdb")


def export(db: Path, start: str, end: str, out: Path) -> None:
    con = duckdb.connect(str(db), read_only=True)
    codes = [row[0] for row in con.execute(
        "SELECT DISTINCT ts_code FROM index_membership_snapshot WHERE index_code='000905.SH'"
    ).fetchall()]
    print(f"中证500历史成分 {len(codes)} 只", flush=True)
    marks = ",".join("?" for _ in codes)

    prices = con.execute(f"""
        SELECT d.ts_code AS ticker, d.trade_date,
               d.open, d.high, d.low, d.close, d.vol, d.amount,
               a.adj_factor
        FROM daily d
        JOIN adj_factor a USING(ts_code, trade_date)
        WHERE d.trade_date BETWEEN ? AND ? AND d.ts_code IN ({marks})
        ORDER BY ticker, trade_date
    """, [start, end, *codes]).fetchdf()
    prices["trade_date"] = pd.to_datetime(prices.trade_date)
    if prices.duplicated(["ticker", "trade_date"]).any():
        raise ValueError("行情包含重复股票日期")
    if prices.adj_factor.isna().any() or prices.adj_factor.le(0).any():
        raise ValueError("部分行情缺少有效复权因子")
    dest = out / "data/processed/daily"
    dest.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(dest / "csi500_processed_daily.parquet", index=False)
    print(f"行情 {len(prices)} 行，{prices.trade_date.min().date()} 至 {prices.trade_date.max().date()}", flush=True)

    caps = con.execute(f"""
        SELECT ts_code, trade_date, total_mv, circ_mv
        FROM daily_basic
        WHERE trade_date BETWEEN ? AND ? AND ts_code IN ({marks})
        ORDER BY ts_code, trade_date
    """, [start, end, *codes]).fetchdf()
    caps["trade_date"] = pd.to_datetime(caps.trade_date)
    reference = out / "data/reference/csi500"
    reference.mkdir(parents=True, exist_ok=True)
    caps.to_parquet(reference / "daily_basic.parquet", index=False)
    print(f"市值 {len(caps)} 行", flush=True)
    con.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--start", default="2019-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    export(args.db, args.start, args.end, args.out)


if __name__ == "__main__":
    main()
