"""组合构建策略：行业配额、换手缓冲与凸优化权重。

在 Qlib 的 TopkDropoutStrategy 和 WeightStrategyBase 之上扩展，
默认参数下与原等权 Top-K 行为一致。
"""
from __future__ import annotations

import copy
from typing import Callable

import numpy as np
import pandas as pd
from qlib.backtest.position import Position
from qlib.contrib.strategy.signal_strategy import TopkDropoutStrategy, WeightStrategyBase


class _TransformSignal:
    """包装原始信号，在策略每次读取时应用一次变换。"""

    def __init__(self, base, transform: Callable[[pd.Series], pd.Series]):
        self.base = base
        self.transform = transform

    def get_signal(self, start_time=None, end_time=None):
        value = self.base.get_signal(start_time=start_time, end_time=end_time)
        if value is None:
            return None
        if isinstance(value, pd.DataFrame):
            value = value.iloc[:, 0]
        return self.transform(value)


class ConstrainedTopkStrategy(TopkDropoutStrategy):
    """等权 Top-K，可选行业配额与持仓换手缓冲。

    industry 与 caps 是 MultiIndex(trade_date, ticker) 的 Series。
    quota=True 时按当日成分股市值的行业权重分配持仓名额。
    hold_buffer 给持仓股票的分数加上若干倍截面标准差，减少边缘换手。
    """

    def __init__(self, *, industry: pd.Series | None = None, caps: pd.Series | None = None,
                 quota: bool = False, hold_buffer: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        if quota and (industry is None or caps is None):
            raise ValueError("行业配额需要 industry 和 caps")
        self.industry = industry
        self.caps = caps
        self.quota = quota
        self.hold_buffer = float(hold_buffer)
        self._context: tuple[pd.Timestamp, Position] | None = None

    def generate_trade_decision(self, execute_result=None):
        step = self.trade_calendar.get_trade_step()
        start_time, _ = self.trade_calendar.get_step_time(step)
        self._context = (start_time, copy.deepcopy(self.trade_position))
        original = self.signal
        self.signal = _TransformSignal(original, self._adjust)
        try:
            return super().generate_trade_decision(execute_result)
        finally:
            self.signal = original
            self._context = None

    def _adjust(self, scores: pd.Series) -> pd.Series:
        date, position = self._context
        scores = scores.astype(float).copy()
        finite = np.isfinite(scores)
        sigma = scores[finite].std()
        held = position.get_stock_list()
        if self.quota:
            chosen = self._quota_select(scores, date)
            scores.loc[~scores.index.isin(chosen)] = -np.inf
        if self.hold_buffer and np.isfinite(sigma) and sigma > 0:
            boost = scores.index.isin(held) & np.isfinite(scores)
            scores.loc[boost] += self.hold_buffer * sigma
        return scores

    def _quota_select(self, scores: pd.Series, date: pd.Timestamp) -> pd.Index:
        """按行业市值权重分配 topk 个名额，行业内取分数最高。"""
        if date not in self.industry.index.get_level_values(0):
            return scores.replace([np.inf, -np.inf], np.nan).nlargest(self.topk).index
        industry = self.industry.loc[date]
        cap = self.caps.loc[date]
        frame = pd.DataFrame({"score": scores, "industry": industry, "cap": cap})
        frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
        if frame.empty:
            return scores.replace([np.inf, -np.inf], np.nan).nlargest(self.topk).index
        bench = frame.groupby("industry")["cap"].sum()
        bench = bench / bench.sum()
        raw = bench * self.topk
        quota = np.floor(raw).astype(int)
        remainder = int(self.topk - quota.sum())
        if remainder > 0:
            for name in (raw - quota).sort_values(ascending=False).index[:remainder]:
                quota[name] += 1
        counts = frame.groupby("industry").size()
        quota = quota.clip(upper=counts.reindex(quota.index).fillna(0)).astype(int)
        while quota.sum() < self.topk:
            spare = (counts - quota)
            spare = spare[spare > 0]
            if spare.empty:
                break
            quota[spare.idxmax()] += 1
        selected: list[str] = []
        for name, n in quota.items():
            if n:
                selected.extend(frame[frame.industry == name].nlargest(n, "score").index)
        return pd.Index(selected)


class MeanVarianceWeightStrategy(WeightStrategyBase):
    """凸优化组合：收益-风险权衡，行业偏离与换手约束。

    variance 是 MultiIndex(trade_date, ticker) 的日收益方差，用于对角风险模型。
    industry 与 caps 同上。默认参数下权重接近等权，便于与 Top-K 对照。
    """

    def __init__(self, *, industry: pd.Series, caps: pd.Series, variance: pd.Series,
                 candidate_n: int = 100, risk_aversion: float = 5.0,
                 turnover_penalty: float = 0.0, industry_dev: float | None = 0.03,
                 turnover_limit: float | None = None, max_weight: float = 0.04,
                 topk: int = 50, verbose: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.industry = industry
        self.caps = caps
        self.variance = variance
        self.candidate_n = int(candidate_n)
        self.risk_aversion = float(risk_aversion)
        self.turnover_penalty = float(turnover_penalty)
        self.industry_dev = industry_dev
        self.turnover_limit = turnover_limit
        self.max_weight = float(max_weight)
        self.topk = int(topk)
        self.verbose = verbose

    def generate_target_weight_position(self, score, current, trade_start_time, trade_end_time):
        import cvxpy as cp

        date = pd.Timestamp(trade_start_time)
        scores = score.iloc[:, 0] if isinstance(score, pd.DataFrame) else score
        scores = scores.astype(float)
        held = current.get_stock_list()
        candidates = scores.nlargest(self.candidate_n).index.union(held).intersection(scores.index)
        if len(candidates) < 2:
            return None
        alpha = scores.reindex(candidates).fillna(scores.min())
        std = alpha.std()
        alpha = ((alpha - alpha.mean()) / std if np.isfinite(std) and std > 0 else alpha * 0).clip(-3, 3)

        current_weight = current.get_stock_weight_dict(only_stock=False)
        w_prev = np.array([current_weight.get(code, 0.0) for code in candidates])
        if w_prev.sum() > 0:
            w_prev = w_prev / w_prev.sum()

        variance = self.variance.reindex(candidates).fillna(self.variance.median()).to_numpy()
        variance = np.clip(variance, 1e-8, None)

        industry = self.industry.loc[date].reindex(candidates).fillna("UNKNOWN")
        dummies = pd.get_dummies(industry)
        # 只约束候选集中真实出现的行业，并在这些行业上重新归一化基准权重。
        present = dummies.columns[dummies.any()]
        dummies = dummies[present]
        exposure = dummies.to_numpy().T.astype(float)
        bench = self._benchmark_industry(date).reindex(present).fillna(0).to_numpy()
        if bench.sum() > 0:
            bench = bench / bench.sum()

        n = len(candidates)
        w = cp.Variable(n)
        t = cp.Variable(n)
        expression = (
            -alpha.to_numpy() @ w
            + self.risk_aversion * cp.sum(cp.multiply(variance, cp.square(w)))
            + self.turnover_penalty * cp.sum(t)
        )
        constraints = [cp.sum(w) == 1, w >= 0, w <= self.max_weight,
                       t >= w - w_prev, t >= w_prev - w]
        if self.industry_dev is not None:
            # 候选集不一定覆盖基准的全部行业权重，用松弛变量保证可行并惩罚偏离。
            slack = cp.Variable(len(bench), nonneg=True)
            constraints += [exposure @ w - bench <= self.industry_dev + slack,
                            exposure @ w - bench >= -self.industry_dev - slack]
            expression = expression + 50.0 * cp.sum(slack)
        # 首日没有持仓时换手约束无意义，且 sum(t)=1 必然超过上限。
        if self.turnover_limit is not None and w_prev.sum() > 0:
            constraints.append(cp.sum(t) <= self.turnover_limit)
        problem = cp.Problem(cp.Minimize(expression), constraints)
        try:
            problem.solve(solver=cp.OSQP, verbose=self.verbose)
        except Exception:
            problem.solve(verbose=self.verbose)
        if w.value is None:
            return None
        weights = pd.Series(np.clip(w.value, 0.0, None), index=candidates)
        weights = weights[weights > 1e-4]
        if weights.sum() <= 0:
            return None
        # 只保留权重最大的 topk 只，避免连续权重产生大量零碎交易。
        if len(weights) > self.topk:
            weights = weights.nlargest(self.topk)
        weights = weights / weights.sum()
        return weights.to_dict()

    def _benchmark_industry(self, date: pd.Timestamp) -> pd.Series:
        """当日全成分股的行业市值权重。"""
        if date not in self.industry.index.get_level_values(0):
            return pd.Series(dtype=float)
        industry = self.industry.loc[date]
        cap = self.caps.loc[date]
        frame = pd.DataFrame({"industry": industry, "cap": cap}).dropna()
        if frame.empty:
            return pd.Series(dtype=float)
        weights = frame.groupby("industry")["cap"].sum()
        return weights / weights.sum()
