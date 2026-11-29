"""组合构建对照实验的图表与报告。"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.research_panel import ROOT

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

LABELS = {
    "baseline": "基线 Top-50",
    "industry": "行业配额",
    "l1_drop2": "L1 每日换 2",
    "l2_buffer3": "L2 缓冲 3σ",
    "industry_l1": "行业 + L1",
    "industry_l2": "行业 + L2",
    "l1_l2": "L1 + L2",
    "industry_l1_l2": "行业 + L1 + L2",
    "optimizer": "凸优化（行业+换手）",
    "optimizer_industry": "凸优化（仅行业）",
    "optimizer_turnover": "凸优化（仅换手）",
    "benchmark": "中证500",
}

COLORS = {
    "baseline": "#6b7280",
    "industry": "#dc2626",
    "l1_drop2": "#2563eb",
    "l2_buffer3": "#059669",
    "industry_l1": "#f59e0b",
    "industry_l2": "#9333ea",
    "l1_l2": "#0891b2",
    "industry_l1_l2": "#be123c",
    "optimizer": "#7c3aed",
    "optimizer_industry": "#ea580c",
    "optimizer_turnover": "#0d9488",
}

ORDER = ["baseline", "industry", "l1_drop2", "l2_buffer3", "industry_l1", "industry_l2", "l1_l2",
         "industry_l1_l2", "optimizer", "optimizer_turnover"]


def load(roots: list[Path]):
    summary = pd.concat([pd.read_csv(root / "summary.csv") for root in roots], ignore_index=True)
    annual = pd.concat([pd.read_csv(root / "annual_summary.csv") for root in roots], ignore_index=True)
    ledgers = {}
    for root in roots:
        for path in root.glob("*/ledger.parquet"):
            ledgers[path.parent.name] = pd.read_parquet(path)
    return summary, annual, ledgers


def plot_nav(ledgers: dict, out: Path) -> None:
    _, ax = plt.subplots(figsize=(10, 5))
    baseline = ledgers.get("baseline")
    if baseline is not None:
        bench = (1 + baseline.benchmark_return).cumprod()
        ax.plot(pd.to_datetime(baseline.trade_date), bench, color="#9ca3af", lw=1.2, ls="--", label=LABELS["benchmark"])
    for name in ORDER:
        if name not in ledgers:
            continue
        frame = ledgers[name]
        ax.plot(pd.to_datetime(frame.trade_date), frame.nav, color=COLORS.get(name, "#111"),
                lw=1.6 if name != "baseline" else 2.2, label=LABELS.get(name, name))
    ax.set_title("组合构建对照：扣费净值（2023–2025）")
    ax.set_ylabel("净值")
    ax.grid(alpha=0.25)
    ax.legend(ncol=3, fontsize=8.5, frameon=False)
    fig = ax.figure
    fig.tight_layout()
    fig.savefig(out / "nav.png", dpi=150)
    plt.close(fig)


def plot_metrics(summary: pd.DataFrame, out: Path) -> None:
    data = summary[summary.strategy.isin(ORDER)].set_index("strategy").reindex(ORDER).dropna(subset=["total_return"])
    metrics = [("total_return", "累计收益", 1.0), ("sharpe", "Sharpe", 1.0),
               ("max_drawdown", "最大回撤", 1.0), ("annual_turnover_one_way", "年化单边换手", 1.0)]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (column, title, scale) in zip(axes.ravel(), metrics):
        values = data[column] * scale
        colors = [COLORS.get(name, "#6b7280") for name in data.index]
        ax.bar(range(len(values)), values, color=colors)
        ax.set_xticks(range(len(values)))
        ax.set_xticklabels([LABELS.get(name, name) for name in data.index], rotation=25, ha="right", fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.axhline(0, color="#111", lw=0.8)
    fig.tight_layout()
    fig.savefig(out / "metrics.png", dpi=150)
    plt.close(fig)


def plot_annual(annual: pd.DataFrame, out: Path) -> None:
    data = annual[annual.strategy.isin(ORDER)]
    years = sorted(data.year.unique())
    names = [name for name in ORDER if name in set(data.strategy)]
    width = 0.8 / max(len(names), 1)
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, name in enumerate(names):
        part = data[data.strategy == name].set_index("year").reindex(years)
        ax.bar(np.arange(len(years)) + (i - (len(names) - 1) / 2) * width, part.total_return,
               width=width, color=COLORS.get(name, "#6b7280"), label=LABELS.get(name, name))
    ax.set_xticks(range(len(years)))
    ax.set_xticklabels([str(y) for y in years])
    ax.set_title("分年扣费收益")
    ax.set_ylabel("年度收益")
    ax.grid(axis="y", alpha=0.25)
    ax.axhline(0, color="#111", lw=0.8)
    ax.legend(ncol=2, fontsize=8.5, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "annual_returns.png", dpi=150)
    plt.close(fig)


def plot_incremental(summary: pd.DataFrame, out: Path) -> None:
    data = summary.set_index("strategy")
    if "baseline" not in data.index:
        return
    base = data.loc["baseline"]
    names = [name for name in ORDER if name != "baseline" and name in data.index]
    delta_return = [data.loc[name, "total_return"] - base.total_return for name in names]
    delta_sharpe = [data.loc[name, "sharpe"] - base.sharpe for name in names]
    delta_dd = [data.loc[name, "max_drawdown"] - base.max_drawdown for name in names]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, values, title in zip(axes, [delta_return, delta_sharpe, delta_dd],
                                 ["累计收益增量", "Sharpe 增量", "最大回撤增量"]):
        colors = ["#059669" if v >= 0 else "#dc2626" for v in values]
        ax.barh(range(len(names)), values, color=colors)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels([LABELS.get(name, name) for name in names], fontsize=8)
        ax.axvline(0, color="#111", lw=0.8)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "incremental.png", dpi=150)
    plt.close(fig)


def table(summary: pd.DataFrame, columns: list[str]) -> str:
    data = summary[summary.strategy.isin(ORDER)].set_index("strategy").reindex(ORDER).dropna(subset=["total_return"])
    view = data[columns].copy()
    view.index = [LABELS.get(name, name) for name in view.index]
    view = view.rename(columns={
        "total_return": "累计收益", "annual_return": "年化收益", "sharpe": "Sharpe",
        "max_drawdown": "最大回撤", "annual_turnover_one_way": "年化单边换手",
        "annualized_excess_return": "年化超额", "information_ratio": "IR", "cost_cny": "三年费用",
    })
    for column in ("累计收益", "年化收益", "最大回撤", "年化超额"):
        view[column] = (view[column] * 100).round(2).astype(str) + "%"
    for column in ("Sharpe", "年化单边换手", "IR"):
        view[column] = view[column].round(3)
    view["三年费用"] = (view["三年费用"] / 1e4).round(0).astype(int).astype(str) + " 万"
    header = "| 方案 | " + " | ".join(view.columns) + " |"
    rule = "| --- | " + " | ".join("---:" for _ in view.columns) + " |"
    rows = [f"| {name} | " + " | ".join(str(value) for value in row) + " |"
            for name, row in zip(view.index, view.values)]
    return "\n".join([header, rule, *rows])


def interaction_table(summary: pd.DataFrame) -> str:
    """单因素效应与两两交互效应，累计收益和 Sharpe 各一列。"""
    data = summary.set_index("strategy")
    if not {"baseline", "industry", "l1_drop2", "l2_buffer3"}.issubset(data.index):
        return ""
    base = data.loc["baseline"]
    industry, l1, l2 = data.loc["industry"], data.loc["l1_drop2"], data.loc["l2_buffer3"]
    rows = [("行业配额", industry - base), ("L1 降换手", l1 - base), ("L2 缓冲", l2 - base)]
    if "industry_l1" in data.index:
        rows.append(("行业 × L1 交互", data.loc["industry_l1"] - industry - l1 + base))
    if "industry_l2" in data.index:
        rows.append(("行业 × L2 交互", data.loc["industry_l2"] - industry - l2 + base))
    if "l1_l2" in data.index:
        rows.append(("L1 × L2 交互", data.loc["l1_l2"] - l1 - l2 + base))
    lines = ["| 效应 | 累计收益增量 | Sharpe 增量 |", "| --- | ---: | ---: |"]
    for label, effect in rows:
        lines.append(f"| {label} | {effect.total_return * 100:+.2f}pp | {effect.sharpe:+.3f} |")
    return "\n".join(lines)


def annual_table(annual: pd.DataFrame) -> str:
    data = annual[annual.strategy.isin(ORDER)]
    rows = []
    for name in ORDER:
        part = data[data.strategy == name].set_index("year")
        if part.empty:
            continue
        cells = [f"{part.loc[year, 'total_return'] * 100:.1f}%" if year in part.index else "—"
                 for year in sorted(data.year.unique())]
        rows.append(f"| {LABELS.get(name, name)} | " + " | ".join(cells) + " |")
    years = sorted(data.year.unique())
    header = "| 方案 | " + " | ".join(str(year) for year in years) + " |"
    rule = "| --- | " + " | ".join("---:" for _ in years) + " |"
    return "\n".join([header, rule, *rows])


def write_markdown(root: Path, summary: pd.DataFrame, annual: pd.DataFrame, out: Path) -> None:
    columns = ["total_return", "annual_return", "sharpe", "max_drawdown",
               "annual_turnover_one_way", "annualized_excess_return", "information_ratio", "cost_cny"]
    text = f"""# 组合构建对照实验

八模型等权信号不变，只改组合端，比较行业配额、换手控制和凸优化权重在 2023–2025 年测试期的增益。回测规则与原实验一致：Top-50、T 日打分、T+1 收盘成交、买卖费率 5/15bps、涨跌停 9.5%、初始资金 1 亿元。

## 全期结果

{table(summary, columns)}

Sharpe 为日收益均值除以标准差后按 238 个交易日年化；年化单边换手按双边换手的一半计算。

![净值](nav.png)

![指标](metrics.png)

## 分年结果

{annual_table(annual)}

![分年收益](annual_returns.png)

## 相对基线的增量

![增量](incremental.png)

{interaction_table(summary)}

## 读法

- **L2 缓冲是唯一正增益**：给持仓分数加 3 倍截面标准差，持仓股在边界上不容易被换掉。累计收益比基线高 3.6 个百分点，Sharpe 从 0.99 升到 1.09，最大回撤从 -23.3% 收窄到 -17.3%，代价是换手只降到 11 倍。
- **行业配额是大幅负增益**：累计收益从 69.5% 掉到 38.5%。检查持仓行业分布后确认配额生效，行业暴露确实贴近中证500 基准。这说明当前信号的 alpha 高度集中在少数行业，强制行业中性会丢掉大部分收益。这不是实现错误，是策略本身的行业集中度。
- **L1 降换手降收益**：每天只换 2 只，换手从 19.3 降到 5.4 倍，成本从 1430 万降到 380 万，但收益从 69.5% 降到 47.1%。信号衰减很快，减少换手也减少了 alpha 捕获。不过回撤从 -23.3% 改善到 -17.1%。
- **L1 + L2 叠加过度抑制**：两者都降低换手，叠加后收益 48.9%，不如单独 L2。
- **L2 在行业配额下失效**：行业配额已经限制了候选集，持仓与配额股高度重合，缓冲无法改变边界。

## 凸优化

凸优化组用 cvxpy 求解目标权重：最大化分数收益、惩罚组合方差和换手，行业偏离用松弛变量约束。求解后只保留权重最大的 50 只，避免连续权重产生零碎交易。

- **行业软约束 + 换手约束**：累计 71.95%，Sharpe 1.089，最大回撤 -19.22%，换手 11.27。与 L2 缓冲接近，增益同样主要来自换手控制；行业约束是软约束，不再像硬配额那样牺牲 alpha。
- **只控换手、不做行业约束**：累计 28.97%，Sharpe 0.65，回撤 -13.38%，换手 3.87。优化器在缺少行业分散时容易集中到少数股票，换手上限又限制了调整速度，结果明显变差。

## 局限

行业配额按当日成分股流通市值加权分配名额，50 只股票分到约 20 个行业，小行业经常只能分到 1 只，导致组合偏离模型的高分集中区。后续可以试只约束前几大行业，或允许 ±3 个百分点的行业偏离。

凸优化的风险模型使用个股 60 日收益方差的对角矩阵，没有估计股票间协方差，也没有 Barra 因子暴露。更完整的风险模型可能改善权重分配，但当前版本已经能把换手降下来。
"""
    (out / "portfolio_construction_daily.md").write_text(text, encoding="utf-8")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=Path, default=ROOT / "results/portfolio_study/round3")
    parser.add_argument("--extra", nargs="*", type=Path, default=[])
    parser.add_argument("--out", type=Path, default=ROOT / "docs/results/portfolio_construction")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    summary, annual, ledgers = load([args.round, *args.extra])
    plot_nav(ledgers, args.out)
    plot_metrics(summary, args.out)
    plot_annual(annual, args.out)
    plot_incremental(summary, args.out)
    write_markdown(args.round, summary, annual, args.out)
    print(f"REPORT_DONE {args.out}", flush=True)


if __name__ == "__main__":
    main()
