# Submission Notes - Bitcoin Next-Hour Range Forecast

## Candidate Details
- Name: Varshith Yadav
- Email: varshithyadav587@gmail.com
- Polaris Batch: 4th semester

## Problem Framing
This is a probabilistic forecasting task.  
Goal: produce a well-calibrated 95% interval for BTC price one hour ahead with tight width.

## Architecture
The project follows a modular 4-layer architecture:

1. Data Layer (`data.py`)
- Fetches BTCUSDT 1-hour candles from Binance Vision API.
- Handles pagination and keeps only closed candles.

2. Model Layer (`model.py`)
- Computes log returns from close prices.
- Estimates drift (`mu`) and rolling volatility (`vol`, 48-hour window).
- Runs Monte Carlo simulation for next-hour prices.
- Applies tail clipping (0.5%-99.5%) and calibration scaling.
- Outputs 95% interval (`low_95`, `high_95`).

3. Backtest Layer (`backtest.py`)
- Runs strict no-peek walk-forward backtest on last 720 hours.
- Uses only historical data available at each timestamp.
- Computes Coverage, Mean Width, and Winkler score.

4. Presentation Layer (`app.py`)
- Streamlit dashboard for live inference and visualization.
- Shows current price, next-hour 95% range, interval width, chart ribbon, and backtest metrics.
- Loads metrics from file and computes fallback metrics if missing.

Pipeline:
`Binance candles -> log returns -> rolling vol + MC simulation -> calibration -> 95% interval -> backtest metrics -> dashboard`

## Modeling Approach
1. Compute log returns from BTC hourly closes.
2. Estimate:
- Drift (`mu`) = mean of returns.
- Volatility (`vol`) = rolling std (48-hour window).
3. Simulate thousands of next-hour returns.
4. Convert to next-hour price distribution.
5. Apply clipping + calibration.
6. Read 95% interval from percentiles.

## Key Design Choices
1. No data leakage
- Prediction at time `t` uses only information available at `t`.

2. Rolling volatility
- Better adapts to BTC volatility clustering than constant-vol assumptions.

3. Calibration over model complexity
- Post-simulation calibration gave stronger real-world coverage than adding unnecessary complexity.

## Backtest Results (30-Day Walk-Forward)
- Total predictions: 720

| Metric | Value |
|---|---|
| Coverage (target 0.95) | **0.9486** |
| Mean Width | **$1,213.03** |
| Mean Winkler Score | **$1,740.89** |

Coverage is within 1 percentage point of target and intervals are reasonably tight.

## Live Dashboard
The dashboard:
- Fetches latest BTC data from Binance.
- Generates fresh next-hour interval.
- Displays:
- Current price
- Predicted 95% range
- Range width
- Backtest metrics
- Last-50-bars chart with next-hour ribbon

## Limitations
- Assumes approximately Gaussian return innovations.
- Does not explicitly model extreme jumps/regime switches.

## Future Improvements
1. Student-t innovations for fatter tails.
2. Adaptive calibration updates.
3. Regime-aware volatility model.
4. Multi-horizon intervals.

## Links
- GitHub Repo: (add link)
- Live Dashboard: (add link)
