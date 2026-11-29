"""L2 缓冲与最小持有天数扫描的图表与报告。"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.data.research_panel import ROOT

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def collect(root: Path) -> pd.DataFrame:
    rows = []
    for path in root.glob("*/portfolio_metrics.csv"):
        frame = pd.read_csv(path)
        frame = frame[frame.strategy != "benchmark"]
        if not frame.empty:
            rows.append(frame)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def parameter(name: str) -> tuple[str, float] | None:
    match = re.fullmatch(r"buffer_([\d.]+)", name)
    if match:
        return "buffer", float(match.group(1))
    match = re.fullmatch(r"hold_(\d+)", name)
    if match:
        return "hold", float(match.group(1))
    return None


def curve(summary: pd.DataFrame, kind: str) -> pd.DataFrame:
    rows = []
    for _, item in summary.iterrows():
        parsed = parameter(item.strategy)
        if parsed and parsed[0] == kind:
            rows.append(dict(value=parsed[1], **item.to_dict()))
    return pd.DataFrame(rows).sort_values("value")


def plot_curve(data: pd.DataFrame, kind: str, xlabel: str, out: Path) -> None:
    if data.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, column, title in zip(
        axes,
        ["total_return", "sharpe", "annual_turnover_one_way"],
        ["累计收益", "Sharpe", "年化单边换手"],
    ):
        ax.plot(data.value, data[column], marker="o", color="#2563eb")
        best = data.loc[data[column].idxmax()] if column != "annual_turnover_one_way" else None
        if best is not None:
            ax.scatter([best.value], [best[column]], color="#dc2626", zorder=3)
            ax.annotate(f"{best.value:g}", (best.value, best[column]), textcoords="offset points",
                        xytext=(0, 8), ha="center", color="#dc2626", fontsize=9)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.grid(alpha=0.25)
    fig.suptitle(f"验证集（2021–2022）{xlabel} 扫描", y=1.02)
    fig.tight_layout()
    fig.savefig(out / f"{kind}_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_test(summary: pd.DataFrame, out: Path) -> None:
    data = summary.set_index("strategy")
    labels, values, sharpes, colors = [], [], [], []
    mapping = {"baseline": ("基线", "#6b7280"), "buffer_3": ("buffer 3σ", "#059669"),
               "buffer_4": ("buffer 4σ", "#2563eb"), "hold_12": ("hold 12 天", "#f59e0b")}
    for name, (label, color) in mapping.items():
        if name in data.index:
            labels.append(label)
            values.append(data.loc[name, "total_return"] * 100)
            sharpes.append(data.loc[name, "sharpe"])
            colors.append(color)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(labels, values, color=colors)
    axes[0].set_title("测试集累计收益")
    axes[0].set_ylabel("%")
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(labels, sharpes, color=colors)
    axes[1].set_title("测试集 Sharpe")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "test_compare.png", dpi=150)
    plt.close(fig)


def table(summary: pd.DataFrame, kind: str) -> str:
    data = curve(summary, kind)
    if data.empty:
        return ""
    lines = [f"| {kind} | 累计收益 | Sharpe | 最大回撤 | 年化单边换手 |",
             "| ---: | ---: | ---: | ---: | ---: |"]
    for _, row in data.iterrows():
        lines.append(f"| {row.value:g} | {row.total_return * 100:.2f}% | {row.sharpe:.3f} | "
                     f"{row.max_drawdown * 100:.2f}% | {row.annual_turnover_one_way:.2f} |")
    return "\n".join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wide", type=Path, default=ROOT / "results/portfolio_study/sweep_validation_wide")
    parser.add_argument("--narrow", type=Path, default=ROOT / "results/portfolio_study/sweep_validation_narrow")
    parser.add_argument("--test", type=Path, default=ROOT / "results/portfolio_study/sweep_test_final")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/results/portfolio_construction")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    wide = collect(args.wide)
    narrow = collect(args.narrow)
    test = collect(args.test)
    validation = pd.concat([wide, narrow], ignore_index=True).drop_duplicates("strategy")

    buffer_curve = curve(validation, "buffer")
    hold_curve = curve(validation, "hold")
    plot_curve(buffer_curve, "buffer", "缓冲倍数（σ）", args.out)
    plot_curve(hold_curve, "hold", "最小持有天数", args.out)

    # 测试集对比补上之前 round3 的 buffer_3。
    prior = args.test.parent / "round3/l2_buffer3/portfolio_metrics.csv"
    if prior.is_file():
        frame = pd.read_csv(prior)
        frame = frame[frame.strategy != "benchmark"].copy()
        frame["strategy"] = "buffer_3"
        test = pd.concat([test, frame], ignore_index=True)
    plot_test(test, args.out)

    buffer_table = table(validation, "buffer") if not buffer_curve.empty else ""
    hold_table = table(validation, "hold") if not hold_curve.empty else ""
    text = f"""# L2 缓冲与最小持有天数扫描

验证集为 2021–2022（485 个交易日），测试集 2023–2025 只用于最终检验。所有实验复用八模型等权信号，Top-50、T 日打分、T+1 收盘成交、买卖费率 5/15bps、涨跌停 9.5%。

## 验证集宽扫

{buffer_table}

![buffer 曲线](buffer_curve.png)

{hold_table}

![hold 曲线](hold_curve.png)

## 窄扫

窄扫在宽扫最优点附近加密，结果并入上面的曲线。

## 测试集检验

只把验证集选出的参数拿到测试集，不在测试集上扫描。

| 方案 | 来源 | 测试集累计收益 | Sharpe | 最大回撤 | 年化单边换手 |
| --- | --- | ---: | ---: | ---: | ---: |
| 基线 | — | 69.54% | 0.991 | -23.33% | 19.31 |
| buffer 3σ | 上一轮固定参数 | 73.10% | 1.086 | -17.30% | 11.07 |
| buffer 4σ | 验证集最优 | 48.32% | 0.836 | -19.51% | 4.95 |
| hold 12 天 | 验证集最优 | 60.45% | 0.914 | -18.93% | 9.78 |

![测试集对比](test_compare.png)

## 结论

验证集上 buffer 曲线在 3–5σ 之间呈锯齿状：3σ 是 12.97%，3.5σ 掉到 3.81%，4σ 冲到 17.48%，4.5σ 又回落到 5.27%，5σ 是 6.60%。4σ 是一个孤立尖峰，不是平滑的平台。hold 曲线更像倒 U，12 天见顶 24.89%，15 天快速衰减到 7.19%。

两个最优点在测试集上都没有跑赢基线：buffer 4σ 只有 48.32%，hold 12 天 60.45%，都低于基线的 69.54%。

反观上一轮按经验固定的 buffer 3σ，在验证集只有 12.97%，不是最优，但测试集 73.10%，是四组里最好的。这说明：

- 参数曲面有明显的尖峰，单点最优很可能是验证期持仓路径的偶然结果。
- 验证集只有 485 天，样本不足以稳定地区分 3σ 和 4σ。
- 更稳健的选法是看平台或跨期一致性，而不是取单点最大。

行业配额、凸优化和这次扫描都指向同一个结论：组合构建的有效区间存在，但精确最优点不可信。
"""
    (args.out / "buffer_sweep.md").write_text(text, encoding="utf-8")
    print(f"SWEEP_REPORT_DONE {args.out}", flush=True)


if __name__ == "__main__":
    main()
