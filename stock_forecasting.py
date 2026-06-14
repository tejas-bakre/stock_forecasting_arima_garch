import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from statsmodels.tsa.stattools import adfuller
from pmdarima import auto_arima # type: ignore
from arch import arch_model # type: ignore
import warnings
warnings.filterwarnings("ignore")

# CONFIG 
TICKER      = "AAPL"
START       = "2019-01-01"
HORIZON     = 30          # days to forecast
HIST_PLOT   = 180         # days of history shown in the chart
RESULTS_DIR = "results"

import os; os.makedirs(RESULTS_DIR, exist_ok=True)


# DATA
print(f"Downloading {TICKER} …")
prices = yf.download(TICKER, start=START, auto_adjust=True, progress=False)["Close"].squeeze().dropna()
log_ret = np.log(prices / prices.shift(1)).dropna()

print(f"  {len(log_ret)} daily observations  ({log_ret.index[0].date()} → {log_ret.index[-1].date()})")


# STATIONARITY CHECK 
adf_p = adfuller(log_ret)[1]
print(f"  ADF p-value: {adf_p:.4f}  → {'Stationary ✓' if adf_p < 0.05 else 'Non-stationary'}")


# ARIMA
print("\nFitting ARIMA …")
arima = auto_arima(log_ret, seasonal=False, information_criterion="aic",
                   stepwise=True, suppress_warnings=True, error_action="ignore")
print(f"  Best order: ARIMA{arima.order}")

fc      = arima.predict(n_periods=HORIZON, return_conf_int=True, alpha=0.05)
fc_mean = fc[0]
fc_lo95 = fc[1][:, 0]
fc_hi95 = fc[1][:, 1]
fc_lo80 = fc_mean - 1.28 * (fc_hi95 - fc_mean) / 1.96
fc_hi80 = fc_mean + 1.28 * (fc_hi95 - fc_mean) / 1.96

# Reconstruct price from log-return forecast
last_price = float(prices.iloc[-1])
last_date  = prices.index[-1]
fut_dates  = pd.bdate_range(last_date + pd.Timedelta(days=1), periods=HORIZON)

price_fc    = last_price * np.exp(np.cumsum(np.array(fc_mean)))
price_lo95  = last_price * np.exp(np.cumsum(np.array(fc_lo95)))
price_hi95  = last_price * np.exp(np.cumsum(np.array(fc_hi95)))
price_lo80  = last_price * np.exp(np.cumsum(np.array(fc_lo80)))
price_hi80  = last_price * np.exp(np.cumsum(np.array(fc_hi80)))


# GARCH(1,1) 
print("Fitting GARCH(1,1) …")
garch     = arch_model(log_ret * 100, vol="Garch", p=1, q=1, dist="skewt")
garch_fit = garch.fit(disp="off")
cond_vol  = garch_fit.conditional_volatility / 100 * np.sqrt(252) * 100  # annualised %

garch_fc  = garch_fit.forecast(horizon=HORIZON)
vol_fc    = np.sqrt(garch_fc.variance.values[-1]) / 100 * np.sqrt(252) * 100

print(f"  Current annualised vol: {cond_vol.iloc[-1]:.1f}%")
print(f"  30-day forecast vol:    {vol_fc[-1]:.1f}%")


# PLOTS 
plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(2, 1, figsize=(12, 9))

# Chart Price forecast
ax = axes[0]
hist = prices.iloc[-HIST_PLOT:]
ax.plot(hist.index, hist.values, color="black", lw=1.2, label="Historical Price")
ax.fill_between(fut_dates, price_lo95, price_hi95, alpha=0.2, color="#3B82F6", label="95% CI")
ax.fill_between(fut_dates, price_lo80, price_hi80, alpha=0.35, color="#3B82F6", label="80% CI")
ax.plot(fut_dates, price_fc, "--", color="#1D4ED8", lw=1.5, label="Forecast")
ax.axvline(last_date, color="grey", linestyle=":", lw=1)
ax.set_title(f"ARIMA{arima.order} Price Forecast — {TICKER}", fontweight="bold")
ax.set_ylabel("Price (USD)"); ax.legend(fontsize=9)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

# Chart GARCH volatility
ax2 = axes[1]
vol_hist = cond_vol.iloc[-HIST_PLOT:]
ax2.plot(vol_hist.index, vol_hist.values, color="#64748B", lw=0.9, label="Historical Vol")
ax2.plot(fut_dates, vol_fc, "--", color="#EF4444", lw=1.5, label="Forecast Vol")
ax2.axvline(last_date, color="grey", linestyle=":", lw=1)
ax2.axhline(cond_vol.iloc[-252:].mean(), color="#10B981", linestyle="--",
            lw=1, label="1Y Avg")
ax2.set_title("GARCH(1,1) Annualised Volatility Forecast", fontweight="bold")
ax2.set_ylabel("Volatility (%)"); ax2.legend(fontsize=9)
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/forecast.png", dpi=150)
plt.close()
print("\n✓ forecast.png")


# EXPORT 
fc_df = pd.DataFrame({
    "date":        fut_dates,
    "forecast":    price_fc.round(2),
    "lo_80":       price_lo80.round(2),
    "hi_80":       price_hi80.round(2),
    "lo_95":       price_lo95.round(2),
    "hi_95":       price_hi95.round(2),
    "vol_forecast": vol_fc.round(2),
})
fc_df.to_csv(f"{RESULTS_DIR}/forecast_table.csv", index=False)
print("✓ forecast_table.csv")

print(f"\nCurrent price:     ${last_price:.2f}")
print(f"30-day forecast:   ${price_fc[-1]:.2f}")
print(f"95% range:         ${price_lo95[-1]:.2f} – ${price_hi95[-1]:.2f}")
print(f"\nAll results saved to {RESULTS_DIR}/")
