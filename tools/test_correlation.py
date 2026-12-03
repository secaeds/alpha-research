"""对比向量化滚动相关与逐窗口实现。"""
import numpy as np

from src.factors.price_volume import correlation, covariance, window_correlation, window_covariance


def slow_pair(function, x, y, days):
    n = int(days)
    out = np.full_like(x, np.nan)
    for end in range(n, len(x) + 1):
        out[end - 1] = function(x[end - n:end], y[end - n:end])
    return out


def main() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(320, 20))
    y = rng.normal(size=(320, 20))
    x[5:10, 3] = np.nan
    y[:, 4] = 1.0
    x[:, 7] = 0.0
    for days in (2, 5, 60, 251):
        old = slow_pair(window_correlation, x, y, days)
        new = correlation(x, y, days)
        assert np.allclose(old, new, equal_nan=True, atol=1e-12), (days, np.nanmax(np.abs(old - new)))
        old_cov = slow_pair(window_covariance, x, y, days)
        new_cov = covariance(x, y, days)
        assert np.allclose(old_cov, new_cov, equal_nan=True, atol=1e-12), (days, np.nanmax(np.abs(old_cov - new_cov)))
        print(f"days={days} ok")


if __name__ == "__main__":
    main()
