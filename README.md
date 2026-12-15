# Crypto strategy research

Systematic strategy research on crypto USDT perpetual futures (hourly and 15-minute data, 2021–2025): data collection, a cost-aware backtest, parameter search with time-series cross-validation, robustness checks, and walk-forward portfolio construction across strategies.

This is a cleaned extract of a private research repo. It contains code only: no market data, credentials, account records or live strategy parameters.

## Contents

| Path | What it does |
| --- | --- |
| `data/fetch_bybit_klines.py` | Downloads OHLCV candles for Bybit USDT perpetuals from the public API and updates existing files incrementally. |
| `strategies/open_interest_zscore.py` | Open-interest z-score strategy with a trailing stop. Searches parameters on the first 80% of history using time-series cross-validation and keeps the top 50 sets. |
| `analysis/parameter_sensitivity.py` | Moves each parameter by ±20% to check whether performance falls off a cliff next to the chosen values, and splits PnL by volatility and trend regime. |
| `portfolio/walk_forward_selection.py` | Chooses and weights a subset of strategies on a 90-day training window, scores it on the next 30 days, and rolls forward. Adds bootstrap confidence intervals, significance tests between methods, selection stability, concentration limits and stress scenarios. |

## Method

- **Costs:** 0.06% fee per side and 0.1% slippage on every entry.
- **Parameter search:** only the first 80% of the data is used. Each parameter set is scored by its validation Sharpe ratio across three `TimeSeriesSplit` folds, penalised for the gap between training and validation Sharpe and for variability across folds. Sets with too few trades per year are dropped. Grid search when the space is small, Optuna (quasi-Monte Carlo sampler) when it is large.
- **Hold-out:** the last 20% of the data is kept for a final check.
- **Portfolio:** forward or backward selection, with equal or inverse-volatility weights, all estimated on the training window only.

## Issues found while preparing this version

1. **Look-ahead in strategy selection.** The private version chose each walk-forward subset by its Sharpe ratio on the *test* window. Here the subset and its weights are chosen on the training window and the test window is used once, to score it. On my 17 strategy PnL series, the fix cut the average out-of-sample Sharpe of the four selection methods from 10.1–11.1 to 4.1–4.8.
2. **Still optimistic.** Each strategy's parameters were tuned on 80% of the same history the portfolio is tested on, and the strategies kept were survivors of many signal and coin combinations. A clean test would re-tune inside each training window and correct for the number of trials, for example with a deflated Sharpe ratio. My later BTC and ETH signal research added a pre-registered deflated Sharpe threshold and an untouched lockbox period.
3. **Signal scaling.** The open-interest signal was designed as open interest relative to market cap, but the market-cap term is about 1e-9 of the open-interest term, so the series actually tested is the open-interest level. It is documented in the code rather than changed, because changing it would be a new hypothesis that needs its own search.

## Running it

```bash
pip install -r requirements.txt
python data/fetch_bybit_klines.py                                   # candles -> data/raw/
DATA_FILE=data/raw/combined_SOL.csv python strategies/open_interest_zscore.py
PNL_DIR=portfolio/pnl python portfolio/walk_forward_selection.py   # one CSV per strategy: time, pnl
```

The open-interest strategy expects an hourly CSV with `time`, `close`, `oi` and `mc` columns. I exported open interest and market cap from TradingView, so that file is not produced by the fetcher.
