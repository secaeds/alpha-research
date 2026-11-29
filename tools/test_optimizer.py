"""单日验证凸优化组合是否可行。"""
import pandas as pd

from src.backtest.portfolio_strategies import MeanVarianceWeightStrategy
from src.scripts.portfolio_compare import DEFAULT_PREDICTIONS, build_context


class FakePosition:
    def __init__(self, codes):
        self.codes = codes

    def get_stock_list(self):
        return self.codes

    def get_stock_weight_dict(self, only_stock=False):
        return {code: 1 / len(self.codes) for code in self.codes}


def main() -> None:
    day = pd.Timestamp("2023-06-06")
    pred = pd.read_parquet(DEFAULT_PREDICTIONS, columns=["trade_date", "ticker", "blend_equal", "split"])
    pred = pred[(pd.to_datetime(pred.trade_date) == day) & (pred.split == "test")]
    scores = pred.set_index("ticker").blend_equal
    industry, caps, variance = build_context(pd.DatetimeIndex([day]), scores.index)

    strategy = object.__new__(MeanVarianceWeightStrategy)
    strategy.industry = industry
    strategy.caps = caps
    strategy.variance = variance
    strategy.candidate_n = 100
    strategy.risk_aversion = 5.0
    strategy.turnover_penalty = 5e-4
    strategy.industry_dev = 0.03
    strategy.turnover_limit = 0.1
    strategy.max_weight = 0.04
    strategy.topk = 50
    strategy.verbose = False

    position = FakePosition(scores.nlargest(50).index.tolist())
    weights = strategy.generate_target_weight_position(scores, position, day, day)
    print("求解结果:", None if weights is None else f"{len(weights)} 只，权重和 {sum(weights.values()):.4f}")


if __name__ == "__main__":
    main()
