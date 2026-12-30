# 📉 Time Series Analysis — EMH Testing & ARIMA Forecasting

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![statsmodels](https://img.shields.io/badge/statsmodels-0.14+-lightgrey)
![pandas](https://img.shields.io/badge/pandas-2.0+-150458?logo=pandas&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

> **Regression and Time Series Models** — Homework 2  
> University of Padova | 2024  
> Authors: Cristian Angelini, **Riccardo Caruso** (Lead Developer), Francesco Salvagnin

> **December 2026 revision.** The original group project compared its forecasts with a simulated series, not with a real benchmark.
> The code was corrected, and the forecast evaluation in `macro_forecast.py` added, with AI support for Riccardo Caruso. His co-authors did not take part in the revision.
> See [Corrections](#corrections).

---

## Do the models beat a simple benchmark?

**No.** At every step the models are re-estimated on past data only. None beats its benchmark by a statistically significant margin (Diebold-Mariano test, 5%).
RMSE relative to the benchmark; above 1 means worse than the benchmark:

| Series | Benchmark | AR (BIC), 1 month | AR (BIC), 12 months |
|---|---|---|---|
| CPI | Average change of the last 12 months | 1.04 | 0.90 (p = 0.56) |
| Industrial production | No change | 1.08 | 1.10 (p = 0.02, worse) |
| Unemployment | No change | 1.06 | 1.38 |
| Share prices, daily and monthly | No change | One step ahead: 0.99 to 1.01, none significant | not tested |

![CPI forecasts 12 months ahead](Comparison/cpi_12_months.png)

- For the CPI 12 months ahead, the AR model chosen by BIC is almost always just a constant average change. Its RMSE is 10% lower than the benchmark, but the difference is not significant.
- The ARMA(1,1) in levels used in the first version is worse than the benchmark at both horizons (1.11 and 1.10): it pulls prices back to a constant mean.
- No model saw the 2022 rise in inflation coming. For targets in 2022-2023 the 12-month RMSE is between 1.3 (a constant 2%) and 3.2 points; for 2018-2021 it is between 0.6 and 2.0.

### What each benchmark is for

| Benchmark | Forecast | Question it answers |
|---|---|---|
| No change | Last observed value | Is there anything to predict beyond the current level? |
| Drift | Average past change continues | Does the model add more than a trend? |
| Last 12 months | Average change of the last 12 months (Atkeson and Ohanian, 2001) | Does the model beat the usual hard benchmark for inflation? |
| Same month last year | Change in the same month one year before | Does the model add more than seasonality? |
| 2% target | Inflation at the Bank of Japan target | Would the target alone have been as good? |

**Evaluation.** Expanding window. Targets from January 2018 (1 month, 64 forecasts) and December 2018 (12 months, 53 overlapping forecasts) to April 2023. Diebold-Mariano test on squared errors with the Harvey-Leybourne-Newbold correction and `h - 1` Newey-West lags.

**Limits.** One country and a short sample: the 53 forecasts for 12 months ahead overlap, so they hold little independent information and the test has low power. "Not significant" does not prove that the models are equal. The data are the final revised series, not those available at the time. The p-values are not adjusted for the number of comparisons. The rises in consumption tax (April 2014, October 2019) enter one model as known in advance; that model overpredicts 2019-2020, when free preschool education lowered prices at the same time.

Full tables: [`Comparison/`](Comparison).

---

## 📌 Overview

This project performs a comprehensive time series analysis of **Japanese financial and macroeconomic data**, testing the **Efficient Market Hypothesis (EMH)** through a battery of statistical tests and building **ARIMA/ARMA forecasting models** to predict future price movements.

The analysis covers both **daily and monthly** timeframes across equity and economic indicators.

---

## 📂 Repository Structure

```
Time.Series/
│
├── macro_forecast.py        # Forecast evaluation against benchmarks (2026)
├── test_macro_forecast.py   # Tests
├── Comparison/              # Output of macro_forecast.py
│
├── Completo.py              # Main script — original pipeline (all 7 assignments), corrected
├── fun.py                   # Core utility functions
├── f.py                     # Additional helper functions
│
├── equities.xlsx            # Financial data (5 Japanese equities + Nikkei)
├── economics.xlsx           # Macroeconomic data (CPI, IPI, JGB 10Y, Unemployment)
│
├── Daily/                   # Output plots — daily timeframe analysis
├── Monthly/                 # Output plots — monthly timeframe analysis
├── Economics/               # Output plots — macroeconomic analysis
├── Jarque Bera/             # Normality test output plots
└── originali/               # Raw original data files
```

---

## 📊 Dataset

**Financial Data** — sourced from Yahoo Finance
| Asset | Type | Frequency |
|---|---|---|
| Nikkei 225 | Market Index | Daily & Monthly |
| Nippon Telephone (9425.T, now ReYuu Japan) | Small-cap Equity | Daily & Monthly |
| Sony | Large-cap Equity | Daily & Monthly |
| Keyence | Large-cap Equity | Daily & Monthly |
| Toyota | Large-cap Equity | Daily & Monthly |
| Fast Retailing | Large-cap Equity | Daily & Monthly |

**Macroeconomic Data** — sourced from FRED
| Indicator | Frequency |
|---|---|
| CPI (Consumer Price Index) | Monthly |
| Industrial Production Index | Monthly |
| Japan 10Y Government Bond Yield, **real** (nominal yield minus 12-month CPI inflation) | Monthly |
| Unemployment Rate | Monthly |

**Sample period:** December 2012 – December 2023 for shares, December 2012 – April 2023 for macroeconomic data

---

## 🔬 Methodology

### Assignment 2 — Data Transformation & Return Distribution
- Log-price transformation for financial series (variance stabilization)
- Logarithmic returns: `r_t = 100 * (log(P_t) - log(P_{t-1}))`
- Percentage changes for CPI and industrial production; differences for the bond yield and the unemployment rate
- **Jarque-Bera test** for normality on returns → rejected for all daily series (fat tails). For monthly returns it is not rejected at 5% for Fast Retailing, Keyence and Sony. Daily skewness is negative only for the Nikkei

### Assignment 3 — Stationarity Testing
- **Augmented Dickey-Fuller (ADF)** test with **BIC-driven model selection** (constant / trend / none)
- Log prices: unit root not rejected, stationary in first differences. Exceptions: daily Nikkei and monthly Keyence, where the test rejects a unit root around a trend
- Macroeconomic series (training sample): unit root not rejected for CPI (p = 0.08), industrial production (0.17) and the real bond yield (0.10); rejected for unemployment (0.02)
- These results depend on the sample. On all 125 months, with a constant, the p-values are 0.97 for CPI, 0.03 for industrial production, 0.55 for the bond yield and 0.06 for unemployment

### Assignment 4 — ARMA Model Identification
- **ACF and PACF** visual inspection for order identification
- **BIC grid search** across all (p, d, q) combinations
- First-differenced financial returns → **ARIMA(0,1,0) White Noise**, consistent with EMH (Fama, 1970)
- **Ljung-Box test** on the residuals of the selected model: no autocorrelation at 5% (10 lags), except daily returns of Nippon Telephone (p = 0.03)

### Assignment 5 — ARIMA Forecasting
- One-step out-of-sample forecasts for all series
- Financial returns: forecast collapses to unconditional mean (EMH confirmed)
- Exceptions: NIKKEI Daily → **ARMA(1,0)**; Keyence Monthly → **ARMA(1,0)**
- Economic series: CPI → ARIMA(0,1,1); industrial production and bond yield → ARIMA(0,1,0); unemployment → ARIMA(2,0,3)

### Assignment 6 — ARIMA vs. Random Walk
- Redone in `macro_forecast.py`: see the first section. The models do not outperform the random walk

### Assignment 7 — Volatility Modelling (Squared Log Returns)
- ARMA modelling on **squared log returns** as a volatility proxy
- Results: ARMA(1,1) for most series; AR(4) for Nippon Telephone; ARMA(1,2) for Nikkei
- Some autocorrelation remains in the residuals (Ljung-Box rejects at 20 lags for most series), so these models do not capture all of it
- Squared returns exhibit autocorrelation → volatility is **predictable** even when returns are not
- Findings motivate future implementation of **GARCH/ARCH** models

---

## ⚙️ Setup & Usage

### Requirements
```bash
pip install -r requirements.txt
```

### Run
```bash
python macro_forecast.py              # forecast evaluation, about 15 seconds
python -m pytest test_macro_forecast.py
python Completo.py                    # original pipeline, 10 to 20 minutes
```

All output plots are saved automatically to the corresponding subdirectories (`Daily/`, `Monthly/`, `Economics/`, `Jarque Bera/`).

---

## 📈 Key Results

| Finding | Result |
|---|---|
| Return distribution | Daily: non-normal with fat tails. Monthly: normality not rejected for 3 of 6 series |
| Financial log-prices | Unit root not rejected, except daily Nikkei and monthly Keyence |
| Best ARIMA (most financial) | ARIMA(0,1,0) — White Noise |
| EMH | Returns not predictable with these models, consistent with the weak form. Predictable volatility does not contradict it |
| Volatility predictability | Confirmed via squared log returns ARMA models |
| ARIMA vs. Random Walk | No significant improvement for any series |

---

## Corrections

| Before | Now |
|---|---|
| The "random walk" was a simulated path of +1 and -1 steps starting from 0, unrelated to the data, and no error was measured | Benchmarks computed from the data, relative RMSE and Diebold-Mariano test |
| "ARIMA superior" | Not supported by the data; removed |
| Order chosen with a constant, forecast made without it | Same specification in both steps |
| Unemployment and industrial production "in levels" were forecast from percentage changes | Levels are used |
| Ljung-Box tests and parameter tables came from the last model tried, ARMA(4,4) | They come from the model selected by BIC |
| ADF lags chosen by AIC, deterministic part by BIC | BIC for both |
| Jarque-Bera on log prices | On returns |
| Percentage changes of the bond yield, which crosses zero | Differences |
| ADF table of daily log prices overwritten by that of squared returns | Separate files |
| Bond yield described as nominal | It is the real yield |
| `Nippon_tel` described as the large telecom group NTT | The prices match Nippon Telephone Inc. (9425.T), a small mobile phone retailer; the data are unchanged |

---

## 📚 References

- Atkeson, A., & Ohanian, L. E. (2001). *Are Phillips Curves Useful for Forecasting Inflation?* Federal Reserve Bank of Minneapolis Quarterly Review.
- Diebold, F. X., & Mariano, R. S. (1995). *Comparing Predictive Accuracy.* Journal of Business & Economic Statistics.
- Harvey, D., Leybourne, S., & Newbold, P. (1997). *Testing the Equality of Prediction Mean Squared Errors.* International Journal of Forecasting.

- Fama, E. F. (1970). *Efficient Capital Markets: A Review of Theory and Empirical Work.* Journal of Finance.
- Box, G. E. P., & Jenkins, G. M. (1976). *Time Series Analysis: Forecasting and Control.*
- Jarque, C. M., & Bera, A. K. (1980). *Efficient tests for normality, homoscedasticity and serial independence of regression residuals.*
- Dickey, D. A., & Fuller, W. A. (1979). *Distribution of the estimators for autoregressive time series with a unit root.*

---

## 👥 Authors

| Name | Contribution |
|---|---|
| **Riccardo Caruso** | Lead Developer — Full codebase (all 7 assignments) + Partial report (assignments 4, 5, 7) |
| Cristian Angelini | Partial code (assignments 1–3) + Report writing (all assignments) |
| Francesco Salvagnin | Partial code (assignments 1–3) + Report writing (all assignments) |
