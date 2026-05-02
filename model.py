from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ModelConfig:
    alpha: float = 0.05
    n_sims: int = 10000
    mu_window: int = 168
    vol_window: int = 48
    clip_low_pct: float = 0.5
    clip_high_pct: float = 99.5
    calibration_k: float = 1.10


def simulate_mc_simple(S0: float, mu: float, vol: float, n_sims: int = 5000) -> np.ndarray:
    sims = np.random.normal(mu, vol, n_sims)
    return S0 * np.exp(sims)


def calibrate_samples(samples: np.ndarray, cfg: ModelConfig) -> tuple[np.ndarray, float, float]:
    clipped = np.clip(
        samples,
        np.percentile(samples, cfg.clip_low_pct),
        np.percentile(samples, cfg.clip_high_pct),
    )

    center = clipped.mean()
    calibrated = center + cfg.calibration_k * (clipped - center)

    low, high = np.percentile(
        calibrated,
        [100 * cfg.alpha / 2, 100 * (1 - cfg.alpha / 2)],
    )
    return calibrated, float(low), float(high)


def predict_next_hour_interval(prices: pd.Series, cfg: ModelConfig) -> dict:
    log_ret = np.log(prices / prices.shift(1)).dropna()
    if len(log_ret) < cfg.vol_window + 5:
        raise ValueError("Not enough history for volatility estimation")

    mu = float(log_ret.iloc[-cfg.mu_window:].mean()) if len(log_ret) >= cfg.mu_window else float(log_ret.mean())

    vol = float(log_ret.rolling(cfg.vol_window).std().iloc[-1])
    if not np.isfinite(vol) or vol <= 0:
        vol = float(log_ret.std())

    S0 = float(prices.iloc[-1])
    paths = simulate_mc_simple(S0, mu, vol, n_sims=cfg.n_sims)
    paths, low, high = calibrate_samples(paths, cfg)

    return {
        "S0": S0,
        "mu": mu,
        "vol": vol,
        "low_95": low,
        "high_95": high,
        "width_95": float(high - low),
        "paths": paths,
    }
