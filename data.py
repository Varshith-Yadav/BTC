from __future__ import annotations

from dataclasses import dataclass
import pandas as pd
import requests

BINANCE_URL = "https://data-api.binance.vision/api/v3/klines"


@dataclass(frozen=True)
class BinanceConfig:
    symbol: str = "BTCUSDT"
    interval: str = "1h"


def fetch_binance_klines(symbol: str, interval: str, n_bars: int) -> pd.Series:
    """Fetch closed candles from Binance Vision and return close-price series (UTC index)."""
    all_rows: list[list] = []
    end_ms: int | None = None

    while len(all_rows) < n_bars:
        remaining = n_bars - len(all_rows)
        limit = min(1000, remaining)
        params = {"symbol": symbol, "interval": interval, "limit": limit}
        if end_ms is not None:
            params["endTime"] = end_ms

        resp = requests.get(BINANCE_URL, params=params, timeout=20)
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break

        all_rows = batch + all_rows
        end_ms = batch[0][0] - 1

        if len(batch) < limit:
            break

    if not all_rows:
        raise RuntimeError("No data returned from Binance API")

    df = pd.DataFrame(
        all_rows,
        columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_vol", "n_trades", "taker_base_vol",
            "taker_quote_vol", "ignore",
        ],
    )
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close"] = df["close"].astype(float)

    prices = (
        df.drop_duplicates("open_time")
        .sort_values("open_time")
        .set_index("open_time")["close"]
    )

    # Drop possibly still-open last candle.
    prices = prices.iloc[:-1]
    if prices.empty:
        raise RuntimeError("No closed candles available")

    return prices
