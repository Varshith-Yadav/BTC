from __future__ import annotations

import numpy as np
import pandas as pd

from model import ModelConfig, simulate_mc_simple, calibrate_samples


def evaluate(predictions: pd.DataFrame, alpha: float = 0.05) -> dict:
    actual = predictions["actual"].values
    lo = predictions["low_95"].values
    hi = predictions["high_95"].values
    width = hi - lo

    hits = (actual >= lo) & (actual <= hi)
    coverage = hits.mean()

    miss_lo = np.maximum(lo - actual, 0)
    miss_hi = np.maximum(actual - hi, 0)
    winkler = width + (2 / alpha) * (miss_lo + miss_hi)

    return {
        "coverage_95": float(coverage),
        "mean_width_95": float(width.mean()),
        "mean_winkler": float(winkler.mean()),
        "n_predictions": int(len(actual)),
    }


def run_backtest(
    prices: pd.Series,
    cfg: ModelConfig,
    n_backtest: int = 720,
    train_window: int = 336,
) -> pd.DataFrame:
    log_ret = np.log(prices / prices.shift(1)).dropna()
    prices_arr = prices.values
    n = len(prices_arr)

    test_start = n - 1 - n_backtest
    if test_start < train_window + 5:
        raise ValueError("Not enough warm-up bars for requested backtest window")

    records: list[dict] = []
    for i in range(test_start, n - 1):
        train = log_ret.iloc[max(0, i - train_window):i]
        if len(train) < max(50, cfg.vol_window):
            continue

        mu = float(train.mean())
        vol = float(train.rolling(cfg.vol_window).std().iloc[-1])
        if not np.isfinite(vol) or vol <= 0:
            vol = float(train.std())

        S0 = float(prices_arr[i])
        samples = simulate_mc_simple(S0, mu, vol, n_sims=cfg.n_sims)
        _, low, high = calibrate_samples(samples, cfg)

        actual = float(prices_arr[i + 1])
        width = float(high - low)

        if actual < low:
            winkler = width + (2 / cfg.alpha) * (low - actual)
        elif actual > high:
            winkler = width + (2 / cfg.alpha) * (actual - high)
        else:
            winkler = width

        records.append(
            {
                "timestamp": prices.index[i + 1].isoformat(),
                "actual": actual,
                "low_95": float(low),
                "high_95": float(high),
                "coverage_95": int(low <= actual <= high),
                "width_95": width,
                "winkler_95": float(winkler),
            }
        )

    return pd.DataFrame(records)
