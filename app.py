from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backtest import evaluate, run_backtest
from data import fetch_binance_klines
from model import ModelConfig, predict_next_hour_interval

st.set_page_config(page_title="AlphaI BTC Next-Hour Forecast", page_icon="₿", layout="wide")

SYMBOL = "BTCUSDT"
INTERVAL = "1h"
LIVE_BARS = 500
BACKTEST_FETCH_BARS = 1500
BACKTEST_BARS = 720
METRICS_PATH = Path("backtest_metrics.json")
RESULTS_PATH = Path("backtest_results.jsonl")

CFG = ModelConfig(
    alpha=0.05,
    n_sims=10000,
    mu_window=168,
    vol_window=48,
    clip_low_pct=0.5,
    clip_high_pct=99.5,
    calibration_k=1.10,
)


@st.cache_data(ttl=240)
def load_prices() -> pd.Series:
    return fetch_binance_klines(SYMBOL, INTERVAL, LIVE_BARS)


@st.cache_data(ttl=3600)
def load_backtest_prices() -> pd.Series:
    return fetch_binance_klines(SYMBOL, INTERVAL, BACKTEST_FETCH_BARS)


def load_metrics_from_file() -> dict | None:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return None


@st.cache_data(ttl=3600)
def compute_metrics_fallback() -> dict:
    bt_prices = load_backtest_prices()
    bt_df = run_backtest(bt_prices, CFG, n_backtest=BACKTEST_BARS)
    metrics = evaluate(bt_df, alpha=CFG.alpha)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def save_prediction_snapshot(record: dict) -> None:
    line = json.dumps(record, ensure_ascii=True)
    with RESULTS_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def build_chart(prices: pd.Series, low_95: float, high_95: float) -> go.Figure:
    tail = prices.tail(50)
    last_ts = tail.index[-1]
    next_ts = last_ts + timedelta(hours=1)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=tail.index,
            y=tail.values,
            mode="lines",
            name="BTC Close",
            line=dict(color="#1d4ed8", width=2),
        )
    )

    ribbon_x = [last_ts, next_ts, next_ts, last_ts]
    ribbon_y = [low_95, low_95, high_95, high_95]
    fig.add_trace(
        go.Scatter(
            x=ribbon_x,
            y=ribbon_y,
            fill="toself",
            fillcolor="rgba(22, 163, 74, 0.25)",
            line=dict(color="rgba(22, 163, 74, 0.6)", width=1),
            name="Next-hour 95% interval",
            hoverinfo="skip",
        )
    )

    fig.add_vline(x=last_ts, line_dash="dot", line_color="#64748b")
    fig.update_layout(
        title="Last 50 Closed Bars + Next-Hour Prediction Ribbon",
        xaxis_title="Time (UTC)",
        yaxis_title="BTCUSDT Price (USD)",
        template="plotly_white",
        height=500,
        margin=dict(l=10, r=10, t=55, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


st.title("Bitcoin Next-Hour Range Forecast")

with st.spinner("Fetching latest closed BTCUSDT 1h bars and generating prediction..."):
    prices = load_prices()
    pred = predict_next_hour_interval(prices, CFG)

current_price = pred["S0"]
low_95 = pred["low_95"]
high_95 = pred["high_95"]
width_95 = pred["width_95"]

metrics = load_metrics_from_file()
if metrics is None:
    with st.spinner("Computing backtest metrics (one-time warm-up)..."):
        metrics = compute_metrics_fallback()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Current BTC Price", f"${current_price:,.2f}")
c2.metric("Predicted Low (95%)", f"${low_95:,.2f}")
c3.metric("Predicted High (95%)", f"${high_95:,.2f}")
c4.metric("Range Width", f"${width_95:,.2f}")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Backtest Coverage", "N/A" if metrics["coverage_95"] is None else f"{metrics['coverage_95']:.4f}")
m2.metric("Backtest Mean Width", "N/A" if metrics["mean_width_95"] is None else f"${metrics['mean_width_95']:,.2f}")
m3.metric("Backtest Mean Winkler", "N/A" if metrics["mean_winkler"] is None else f"${metrics['mean_winkler']:,.2f}")
m4.metric("Backtest N", "N/A" if metrics["n_predictions"] is None else f"{metrics['n_predictions']:,}")

st.plotly_chart(build_chart(prices, low_95, high_95), use_container_width=True)

snapshot = {
    "timestamp_utc": pd.Timestamp.utcnow().isoformat(),
    "bar_time_utc": prices.index[-1].isoformat(),
    "current_price": float(current_price),
    "low_95": float(low_95),
    "high_95": float(high_95),
    "width_95": float(width_95),
}

if st.button("Save This Prediction Snapshot"):
    save_prediction_snapshot(snapshot)
    st.success("Saved to backtest_results.jsonl")

st.markdown("### Latest Prediction Snapshot")
st.json(snapshot)
