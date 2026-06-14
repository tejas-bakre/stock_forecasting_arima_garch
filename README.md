# Stock Price Forecasting — ARIMA + GARCH

Forecasts stock prices using ARIMA for the conditional mean and GARCH(1,1) for volatility. Outputs a combined chart with price forecast + confidence bands and an annualised volatility forecast.

## Quickstart
```bash
pip install -r requirements.txt
python stock_forecasting.py
```

## What it does
1. Downloads historical prices from Yahoo Finance
2. Checks stationarity with the ADF test
3. Auto-selects the best ARIMA order by AIC
4. Fits GARCH(1,1) with skewed-t innovations for fat tails
5. Reconstructs a 30-day price-level forecast from log-return forecasts
6. Saves a chart and CSV table to `results/`

## Outputs
| File | Description |
|------|-------------|
| `forecast.png` | Price forecast + GARCH volatility (2-panel) |
| `forecast_table.csv` | Daily forecast values and CI bounds |

## Configuration
```python
TICKER  = "AAPL"    # any Yahoo Finance symbol
START   = "2019-01-01"
HORIZON = 30        # days to forecast
```

## Dependencies
`yfinance`, `pmdarima`, `arch`, `statsmodels`, `pandas`, `matplotlib`
