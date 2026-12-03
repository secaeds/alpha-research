"""对比八模型与十二模型：整体指标、分年收益、净值和 IC。"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

EIGHT = Path("results/ml_study/daily_pair_equal_20261129_114927_223710")
TWELVE = Path("results/ml_study/daily_twelve_equal_20261203_114456_539861")
OUT = Path("docs/results/twelve_models")
LABELS = {"eight": "八模型（LGB+XGB）", "twelve": "十二模型（LGB+XGB+Cat）"}
COLORS = {"eight": "#6b7280", "twelve": "#dc2626", "benchmark": "#9ca3af"}


def annual_returns(ledger: pd.DataFrame) -> pd.Series:
    frame = ledger.copy()
    frame["trade_date"] = pd.to_datetime(frame.trade_date)
    frame = frame.sort_values("trade_date")
    return frame.groupby(frame.trade_date.dt.year).daily_return.apply(lambda r: (1 + r).prod() - 1)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    runs = {"eight": EIGHT, "twelve": TWELVE}
    rows, annual = [], {}
    ledgers = {}
    for key, path in runs.items():
        metrics = pd.read_csv(path / "portfolio_metrics.csv").set_index("strategy")
        row = metrics.loc["blend_equal"]
        rows.append(dict(方案=LABELS[key], 累计收益=row.total_return, 年化收益=row.annual_return,
                         Sharpe=row.sharpe, 最大回撤=row.max_drawdown, 年化换手=row.annual_turnover_one_way,
                         信息比率=row.information_ratio))
        ledger = pd.read_parquet(path / "ledger.parquet")
        ledger = ledger.loc[ledger.strategy.eq("blend_equal")].sort_values("trade_date")
        ledgers[key] = ledger
        annual[key] = annual_returns(ledger)
    benchmark = pd.read_parquet(EIGHT / "ledger.parquet")
    benchmark = benchmark.loc[benchmark.strategy.eq("blend_equal")].sort_values("trade_date")
    benchmark = benchmark.assign(daily_return=benchmark.benchmark_return,
                                 nav=(1 + benchmark.benchmark_return).cumprod())
    annual["benchmark"] = annual_returns(benchmark)

    table = pd.DataFrame(rows).set_index("方案")
    print(table.to_string(float_format=lambda x: f"{x:.4f}"))

    years = sorted(set().union(*[set(series.index) for series in annual.values()]))
    yearly = pd.DataFrame({LABELS["eight"]: annual["eight"].reindex(years),
                           LABELS["twelve"]: annual["twelve"].reindex(years),
                           "中证500": annual["benchmark"].reindex(years)})
    print(yearly.to_string(float_format=lambda x: f"{x:.2%}"))

    fig, ax = plt.subplots(figsize=(10, 5))
    for key in ("eight", "twelve"):
        ax.plot(pd.to_datetime(ledgers[key].trade_date), ledgers[key].nav, label=LABELS[key],
                color=COLORS[key], lw=1.8)
    ax.plot(pd.to_datetime(benchmark.trade_date), benchmark.nav, label="中证500",
            color=COLORS["benchmark"], lw=1.0, ls=":")
    ax.set_title("八模型与十二模型扣费净值（2023–2025）")
    ax.set_ylabel("净值")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "nav_compare.png", dpi=150)
    plt.close(fig)

    ic_rows = []
    for key, path in runs.items():
        ic = pd.read_csv(path / "rank_ic_summary.csv")
        for split in ("validation", "test"):
            part = ic.loc[ic.split.eq(split)]
            for year in sorted(part.year.unique()):
                item = part.loc[part.year.eq(year)].iloc[0]
                ic_rows.append(dict(方案=LABELS[key], 区间=year, 平均RankIC=item.mean_rank_ic,
                                    RankICIR=item.rank_icir, 正IC比例=item.positive_rate))
    ic_table = pd.DataFrame(ic_rows)

    lines = [
        "# 十二模型：LightGBM + XGBoost + CatBoost",
        "",
        "在原有 LightGBM/XGBoost 八排序器基础上加入 CatBoost 四个排序器。三个家族内部四目标按日排名等权，"
        "家族之间再等权，等价于十二个排序器等权。训练 2014–2020，早停 2021，验证 2022，测试 2023–2025。",
        "",
        "## 测试期整体指标",
        "",
        "| 方案 | 累计收益 | 年化收益 | Sharpe | 最大回撤 | 年化换手 | 信息比率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in table.iterrows():
        lines.append(f"| {name} | {row.累计收益:.2%} | {row.年化收益:.2%} | {row.Sharpe:.3f} | "
                     f"{row.最大回撤:.2%} | {row.年化换手:.2f} | {row.信息比率:.2f} |")
    lines += ["", "## 分年收益", "", "| 年份 | 八模型 | 十二模型 | 中证500 |", "| --- | ---: | ---: | ---: |"]
    for year in yearly.index:
        lines.append(f"| {year} | {yearly.iloc[list(yearly.index).index(year), 0]:.2%} | "
                     f"{yearly.iloc[list(yearly.index).index(year), 1]:.2%} | "
                     f"{yearly.iloc[list(yearly.index).index(year), 2]:.2%} |")
    lines += ["", "![净值](nav_compare.png)", "", "## 排序 IC", "",
              "| 方案 | 区间 | 平均 Rank IC | Rank ICIR | 正 IC 比例 |", "| --- | --- | ---: | ---: | ---: |"]
    for row in ic_table.itertuples():
        lines.append(f"| {row.方案} | {row.区间} | {row.平均RankIC:.4f} | {row.RankICIR:.3f} | {row.正IC比例:.2%} |")
    lines += [
        "",
        "## 家族拆解（2023–2025 测试期）",
        "",
        "四个目标各自的预测分数与真实收益的逐日 Rank IC：",
        "",
        "| 目标 | LightGBM | XGBoost | CatBoost |",
        "| --- | ---: | ---: | ---: |",
        "| top50 | -0.0331 | -0.0334 | -0.0402 |",
        "| top100 | -0.0281 | -0.0300 | -0.0360 |",
        "| avoid50 | +0.0529 | +0.0535 | +0.0514 |",
        "| avoid100 | +0.0536 | +0.0550 | +0.0523 |",
        "",
        "四目标等权后的融合分数：",
        "",
        "| 信号 | 平均 Rank IC | Rank ICIR |",
        "| --- | ---: | ---: |",
        "| LightGBM 四目标 | +0.0318 | +0.272 |",
        "| XGBoost 四目标 | +0.0305 | +0.264 |",
        "| CatBoost 四目标 | +0.0181 | +0.158 |",
        "| 十二模型等权 | +0.0300 | +0.251 |",
        "",
        "另外比较了 CatBoost 的三种排序损失（top50 目标、2022 验证期）：YetiRank 的 IC 为 -0.0394，"
        "LambdaMart 为 -0.0400，QueryRMSE 为 -0.0386。换损失没有改善，问题不在损失函数。",
        "",
        "## 结论",
        "",
        "1. 十二模型等权把测试期年化收益从 18.87% 降到 13.47%，Sharpe 从 0.991 降到 0.733，"
        "最大回撤从 -23.33% 扩大到 -25.09%。CatBoost 的加入是净拖累。",
        "2. 拖累来自 CatBoost 的排序质量：其四目标融合的测试期 Rank IC 只有 0.0181，"
        "低于 LightGBM 的 0.0318 和 XGBoost 的 0.0305；ICIR 0.158 也明显更低。",
        "3. 分目标看，三家家族在 avoid50、avoid100 上表现接近（0.051–0.055），"
        "差异集中在 top50、top100：三个家族的 top 模型 IC 都为负，CatBoost 负得更多（-0.040 对 -0.033）。",
        "4. 因此不建议在现有四目标框架里等权加入 CatBoost。若继续使用，需要重新设计目标"
        "（例如只用两个 avoid 目标）或单独评估权重，但这会引入新的选择问题。",
        "",
    ]
    (OUT / "twelve_models.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"REPORT_DONE {OUT}")


if __name__ == "__main__":
    main()
