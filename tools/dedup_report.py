"""对比全量与去冗余特征的八模型结果。"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE = Path("results/ml_study/daily_pair_equal_20261129_114927_223710")
RUNS = {
    "158": (BASE, "blend_equal", "158 因子", "#6b7280"),
    "113": (Path("results/ml_study/daily_pair_dedup_113"), "blend_equal", "113 因子", "#0d9488"),
    "119": (Path("results/ml_study/daily_pair_dedup_119"), "blend_equal", "119 因子", "#2563eb"),
    "ff07": (Path("results/ml_study/daily_pair_dedup_113/ff07_eval"), "blend_ff07", "113 因子 + ff=0.7", "#dc2626"),
}
OUT = Path("docs/results/factor_dedup")


def annual_returns(ledger: pd.DataFrame, column: str = "daily_return") -> pd.Series:
    frame = ledger.copy()
    frame["trade_date"] = pd.to_datetime(frame.trade_date)
    frame = frame.sort_values("trade_date")
    return frame.groupby(frame.trade_date.dt.year)[column].apply(lambda r: (1 + r).prod() - 1)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, annual, ledgers = [], {}, {}
    for key, (path, strategy, label, _) in RUNS.items():
        metrics = pd.read_csv(path / "portfolio_metrics.csv").set_index("strategy").loc[strategy]
        rows.append(dict(方案=label, 累计收益=metrics.total_return, 年化收益=metrics.annual_return,
                         Sharpe=metrics.sharpe, 最大回撤=metrics.max_drawdown,
                         年化换手=metrics.annual_turnover_one_way, 信息比率=metrics.information_ratio))
        ledger = pd.read_parquet(path / "ledger.parquet")
        ledger = ledger.loc[ledger.strategy.eq(strategy)].sort_values("trade_date")
        ledgers[key] = ledger
        annual[key] = annual_returns(ledger)
    benchmark = ledgers["158"][["trade_date", "benchmark_return"]].copy()
    benchmark["nav"] = (1 + benchmark.benchmark_return).cumprod()
    annual["benchmark"] = annual_returns(benchmark.assign(daily_return=benchmark.benchmark_return))
    table = pd.DataFrame(rows).set_index("方案")
    print(table.to_string(float_format=lambda x: f"{x:.4f}"))

    years = sorted(set().union(*[set(series.index) for series in annual.values()]))
    yearly = pd.DataFrame({RUNS[key][2]: annual[key].reindex(years) for key in RUNS})
    yearly["中证500"] = annual["benchmark"].reindex(years)
    print(yearly.to_string(float_format=lambda x: f"{x:.2%}"))

    fig, ax = plt.subplots(figsize=(10, 5))
    for key, (_, _, label, color) in RUNS.items():
        ax.plot(pd.to_datetime(ledgers[key].trade_date), ledgers[key].nav, label=label, color=color, lw=1.6)
    ax.plot(pd.to_datetime(benchmark.trade_date), benchmark.nav, label="中证500",
            color="#9ca3af", lw=1.0, ls=":")
    ax.set_title("因子去冗余与全量特征的八模型扣费净值（2023–2025）")
    ax.set_ylabel("净值")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "nav_compare.png", dpi=150)
    plt.close(fig)

    ic_rows = []
    for key, (path, strategy, label, _) in RUNS.items():
        ic = pd.read_csv(path / "rank_ic_summary.csv")
        match = ic.loc[ic.strategy.eq(strategy) & ic.split.eq("test") & ic.year.eq("all")]
        if match.empty:
            continue
        item = match.iloc[0]
        ic_rows.append(dict(方案=label, 测试RankIC=item.mean_rank_ic, 测试RankICIR=item.rank_icir,
                            正IC比例=item.positive_rate))
    ic_table = pd.DataFrame(ic_rows).set_index("方案")

    lines = [
        "# Alpha158 因子去冗余",
        "",
        "用训练期（2014–2020）因子相关矩阵做贪心筛选：按训练期 Rank IC 绝对值排序，"
        "保留与已选因子相关性不超过阈值的因子。"
        "阈值 0.9 保留 113 个，阈值 0.92 保留 119 个；全量为 158 个。"
        "训练、早停、验证、测试划分与八模型基线完全一致。",
        "",
        "## 测试期整体指标",
        "",
        "| 方案 | 累计收益 | 年化收益 | Sharpe | 最大回撤 | 年化换手 | 信息比率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in table.iterrows():
        lines.append(f"| {name} | {row.累计收益:.2%} | {row.年化收益:.2%} | {row.Sharpe:.3f} | "
                     f"{row.最大回撤:.2%} | {row.年化换手:.2f} | {row.信息比率:.2f} |")
    lines += ["", "## 分年收益", "", "| 年份 | " + " | ".join(yearly.columns) + " |",
              "| --- | " + " | ".join(["---:"] * len(yearly.columns)) + " |"]
    for year in yearly.index:
        lines.append(f"| {year} | " + " | ".join(f"{value:.2%}" for value in yearly.loc[year]) + " |")
    lines += ["", "![净值](nav_compare.png)", "", "## 测试期排序 IC", "",
              "| 方案 | 平均 Rank IC | Rank ICIR | 正 IC 比例 |", "| --- | ---: | ---: | ---: |"]
    for name, row in ic_table.iterrows():
        lines.append(f"| {name} | {row.测试RankIC:.4f} | {row.测试RankICIR:.3f} | {row.正IC比例:.2%} |")
    lines += [
        "",
        "## 验证集调参",
        "",
        "在 113 因子特征上扫描 LightGBM 参数，评估八模型融合后的 2022 年 NDCG 损失：",
        "",
        "| 参数组 | 验证损失 | 相对基准 |",
        "| --- | ---: | ---: |",
        "| 基准 | 0.496439 | — |",
        "| num_leaves=63 | 0.496439 | 0 |",
        "| num_leaves=255 | 0.496439 | 0 |",
        "| max_depth=3 | 0.496922 | +0.000483 |",
        "| min_data_in_leaf=40 | 0.496647 | +0.000208 |",
        "| min_data_in_leaf=160 | 0.496070 | -0.000369 |",
        "| feature_fraction=0.7 | 0.495890 | -0.000549 |",
        "",
        "num_leaves 三组结果完全相同，因为基线的 max_depth=5 把叶子数截断在 32，"
        "改 num_leaves 不会生效。唯一略好的是 feature_fraction=0.7，"
        "但它在测试期的年化只有 15.88%，低于不调参的 113 因子版本。",
        "",
        "## 结论",
        "",
        "1. 去冗余没有提高泛化能力。113 因子年化 17.41%、Sharpe 0.893，"
        "119 因子年化 17.13%、Sharpe 0.889，都低于全量 158 因子的 18.87%、0.991。",
        "2. 测试期和验证期的 Rank IC 也同步下降，说明不是组合层的问题，而是因子信息确实少了。",
        "3. 被丢弃的因子里有训练期 IC 较高的因子（ROC5 0.0439、QTLU10 0.0391、MA30 0.0358），"
        "它们与 MA10、MA20 高度相关，但树模型能从不同窗口的组合中提取增量信息。",
        "4. Alpha158 的冗余大部分是同方向变体（SUMN/SUMD/SUMP、VSUMN/VSUMD 完全共线），"
        "树模型对这类共线性不敏感；去冗余更适合对共线性敏感的线性模型或小样本场景。",
        "5. 验证集调参的改善幅度在 0.001 以内，且 feature_fraction=0.7 在测试期反而更差，"
        "继续在这个方向调参的预期收益很低。",
        "",
    ]
    (OUT / "factor_dedup.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"REPORT_DONE {OUT}")


if __name__ == "__main__":
    main()
