"""按训练期 Rank IC 排序，贪心剔除高相关 Alpha158 因子。"""
import argparse
import json
from pathlib import Path

import pandas as pd

RUN = Path("results/ml_study/alpha158_features_daily")
OUT = Path("results/ml_study/alpha158_dedup")
THRESHOLD = 0.9
TARGET = 120
TRAIN_END = "2020-12-31"
IC_STEP = 5
SAMPLE_STEP = 10


def main() -> None:
    global THRESHOLD, TARGET
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--target", type=int, default=TARGET)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--name", default="selected.json")
    args = parser.parse_args()
    THRESHOLD, TARGET = args.threshold, args.target
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    spec = json.loads((RUN / "alpha158.json").read_text(encoding="utf-8"))
    names = [entry["name"] for entry in spec]
    frame = pd.read_parquet(RUN / "features.parquet", columns=["trade_date", "ticker", "label", *names])
    frame = frame.loc[frame.trade_date.le(TRAIN_END)]
    print(f"训练期 {len(frame)} 行，{frame.trade_date.nunique()} 天", flush=True)

    sample = frame.iloc[::SAMPLE_STEP]
    corr = sample[names].corr(method="pearson")
    print(f"相关矩阵完成，抽样 {len(sample)} 行", flush=True)

    dates = sorted(frame.trade_date.unique())[::IC_STEP]
    rows = []
    for date in dates:
        day = frame.loc[frame.trade_date.eq(date), [*names, "label"]].dropna()
        if len(day) < 20:
            continue
        rows.append(day[names].corrwith(day.label, method="spearman"))
    ic = pd.concat(rows, axis=1).mean(axis=1)
    print(f"Rank IC 完成，{len(rows)} 天", flush=True)

    selected, dropped = [], {}
    for name in ic.abs().sort_values(ascending=False).index:
        conflicts = [kept for kept in selected if abs(corr.at[name, kept]) > THRESHOLD]
        if conflicts:
            dropped[name] = max(conflicts, key=lambda kept: abs(corr.at[name, kept]))
            continue
        selected.append(name)
        if len(selected) >= TARGET:
            break
    selected = [name for name in names if name in set(selected)]

    (out / args.name).write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    report = [
        "# Alpha158 因子去冗余",
        "",
        f"- 训练期：2014-01-02 至 {TRAIN_END}",
        f"- 相关性阈值：|{THRESHOLD}|，抽样步长 {SAMPLE_STEP}",
        f"- IC 抽样：每 {IC_STEP} 个交易日",
        f"- 保留：{len(selected)} 个，丢弃：{len(dropped)} 个",
        "",
        "## 被丢弃因子与冲突对象",
        "",
        "| 因子 | 训练期 Rank IC | 与谁冲突 | 冲突相关 |",
        "| --- | ---: | --- | ---: |",
    ]
    for name, kept in sorted(dropped.items(), key=lambda item: -abs(ic[item[0]]))[:30]:
        report.append(f"| {name} | {ic[name]:+.4f} | {kept} | {corr.at[name, kept]:+.3f} |")
    (out / f"selection_report_{args.target}.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"保留 {len(selected)}，丢弃 {len(dropped)}")
    print("保留 IC 范围", f"{ic[selected].min():+.4f}", f"{ic[selected].max():+.4f}")


if __name__ == "__main__":
    main()
