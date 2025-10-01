# IV Forecast Ensemble

Ensemble ML pipeline to predict option implied volatility more accurately than market quotes.  
Combines econometric volatility forecasts, option surface structure, Greeks, macro events, and NLP sentiment.

## Components
- **Data pipeline**: Load + clean option chains, underlying, news.
- **Models**:
  - GARCH (vol clustering)
  - ARIMA (IV dynamics)
  - PCA + Boosting (surface factors)
  - NLP transformer sentiment
  - Meta-NN stacker
- **Evaluation**:
  - Walk-forward CV
  - RMSE, pinball loss
  - Backtest PnL on relative-value trades

## Usage
```bash
# Train ensemble
python scripts/run_pipeline.py --ticker AAPL --horizon 5d

# Predict next day IV
python scripts/predict_today.py --ticker SPY

# Backtest on sample universe
python scripts/backtest_iv.py --universe tickers.txt
