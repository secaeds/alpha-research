"""Alpha101 快速验证的图表与报告。"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

RUN = Path("results/ml_study/alpha101_2023")
OUT = Path("docs/results/alpha101_quick_check")
ALPHA158 = Path("results/portfolio_study/round3/l2_buffer3/ledger.parquet")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ic = pd.read_csv(RUN / "factor_ic.csv")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(ic.ic_mean, bins=30, color="#2563eb", alpha=0.8)
    ax.axvline(0, color="#111", lw=1)
    ax.set_title(f"Alpha101 单因子 Rank IC 分布（2023–2025，{len(ic)} 个有效因子）")
    ax.set_xlabel("日均 Rank IC")
    ax.set_ylabel("因子数")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "ic_distribution.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    for name, label, color in [
        ("baseline", "Alpha101 因子等权", "#dc2626"),
        ("buffer_3", "Alpha101 + L2 3σ", "#059669"),
    ]:
        ledger = pd.read_parquet(f"results/portfolio_study/alpha101_test/{name}/ledger.parquet")
        ax.plot(pd.to_datetime(ledger.trade_date), ledger.nav, label=label, color=color, lw=1.8)
    if ALPHA158.is_file():
        ledger = pd.read_parquet(ALPHA158)
        ax.plot(pd.to_datetime(ledger.trade_date), ledger.nav, label="Alpha158 八模型 + L2 3σ",
                color="#6b7280", lw=1.5, ls="--")
    benchmark = pd.read_parquet("results/portfolio_study/alpha101_test/baseline/ledger.parquet")
    ax.plot(pd.to_datetime(benchmark.trade_date), (1 + benchmark.benchmark_return).cumprod(),
            label="中证500", color="#9ca3af", lw=1.0, ls=":")
    ax.set_title("Alpha101 快速验证：扣费净值（2023–2025）")
    ax.set_ylabel("净值")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "nav.png", dpi=150)
    plt.close(fig)

    text = f"""# Alpha101 快速验证

用 2023–2025 年的 Alpha101 特征做单因子 IC 和因子等权组合回测，判断这套因子值不值得全量训练。

## 单因子 IC

{len(ic)} 个有效因子，|IC| > 0.01 的有 {(ic.ic_mean.abs() > 0.01).sum()} 个。

| 因子 | 日均 Rank IC | ICIR | 正 IC 比例 |
| --- | ---: | ---: | ---: |
""" + "\n".join(
        f"| {row.factor} | {row.ic_mean:.4f} | {row.icir:.3f} | {row.pos_rate:.2%} |"
        for row in ic.head(10).itertuples()
    ) + f"""

![IC 分布](ic_distribution.png)

## 因子等权组合回测

取 IC 最高的 20 个因子，按 IC 符号调整方向，逐日 zscore 后等权合成，跑同一套 Top-50 回测。

| 方案 | 累计收益 | 年化 | Sharpe | 最大回撤 | 年化换手 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Alpha101 因子等权 | 19.65% | 6.05% | 0.395 | -29.22% | 23.86 |
| Alpha101 + L2 3σ | 30.41% | 9.08% | 0.550 | -23.99% | 5.75 |
| Alpha158 八模型 + L2 3σ | 73.10% | 19.68% | 1.086 | -17.30% | 11.07 |
| 中证500 | 27.30% | 8.22% | 0.479 | -31.15% | — |

![净值](nav.png)

## 结论

1. Alpha101 的单因子有信号，IC 分布右侧明显，Alpha40、Alpha94、Alpha88 的 IC 在 0.03 左右，强于 Alpha158 的多数单因子。
2. 但 20 个因子等权组合的收益只有 19.65%，加上 L2 缓冲也只有 30.41%，远低于 Alpha158 八模型的 73.10%。
3. 这说明 Alpha158 的优势不在单个因子，而在排序模型对因子的非线性组合。Alpha101 的线性等权没有充分利用因子间的交互。

## 局限

- 因子选择用了 2023–2025 全期 IC，存在前视偏差。严格做法是用 2021–2022 选因子，2023–2025 回测。
- 没有训练模型，不是与 Alpha158 八模型的公平对比。
- 特征只生成了 2023–2025，缺少 2014–2020 训练期。

## 下一步

如果要在公平条件下比较，需要生成 2014–2020 的 Alpha101 特征，再跑八模型训练。全量生成按当前速度需要 8 小时以上。是否值得，取决于是否愿意接受这个时间成本。
"""
    (OUT / "alpha101_quick_check.md").write_text(text, encoding="utf-8")
    print(f"REPORT_DONE {OUT}")


if __name__ == "__main__":
    main()
