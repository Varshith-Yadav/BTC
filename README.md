# Bitcoin Next-Hour Range Forecast

Probabilistic BTCUSDT 1-hour forecasting project for the AlphaI x Polaris challenge.

## Objective
Predict a calibrated 95% interval for BTC price one hour ahead:
- High coverage near 0.95
- Narrow interval width

## Architecture
1. `data.py` (Data layer)
- Binance Vision API ingestion
- Pagination and closed-candle filtering

2. `model.py` (Model layer)
- Log-return feature creation
- Drift + rolling volatility estimation
- Monte Carlo simulation
- Tail clipping + calibration scaling
- 95% interval extraction

3. `backtest.py` (Validation layer)
- No-peek walk-forward backtest (720 bars)
- Coverage, Mean Width, Winkler metrics

4. `app.py` (Presentation layer)
- Streamlit UI
- Live prediction, chart ribbon, and backtest metrics

Pipeline:
`BTC candles -> log returns -> rolling vol + MC -> calibration -> prediction interval -> backtest -> dashboard`

## Backtest Results
| Metric | Value |
|---|---|
| Coverage (target 0.95) | **0.9486** |
| Mean Width | **$1,213.03** |
| Mean Winkler | **$1,740.89** |
| Predictions | **720** |

## Project Structure
```text
BTC/
├── app.py
├── data.py
├── model.py
├── backtest.py
├── backtest_results.jsonl
├── backtest_metrics.json
├── requirements.txt
├── README.md
└── submission.md
```

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deployment (Streamlit Community Cloud)
1. Push repo to GitHub.
2. In Streamlit Cloud, select repo.
3. Set main file path to `BTC/app.py`.
4. Set working directory to `BTC` if prompted.

## Links
- Dashboard: [URL](https://btc-predection.streamlit.app/)
- Repository: (add GitHub URL)
