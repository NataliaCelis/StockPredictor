# FAANG+ Stock Price Predictor

A machine learning project that forecasts next-day closing price for major technology companies (Apple, Microsoft, Amazon, Google, Meta, and Nvidia) using Linear Regression and a set of technical indicators.

---

## Dataset

**FAANG Stock Market Data with Technical Indicators**
[Kaggle — vishardmehta/faang-stock-market-data-with-technical-indicators](https://www.kaggle.com/datasets/vishardmehta/faang-stock-market-data-with-technical-indicators?resource=download)

Spans February 2016 – January 2026 (~15,000 rows across 6 tickers).

| Column            | Description                                      |
|-------------------|--------------------------------------------------|
| `Date`            | Trading date                                     |
| `Ticker`          | Stock symbol (AAPL, MSFT, AMZN, GOOGL, META, NVDA) |
| `Open`            | Opening price                                    |
| `High`            | Daily high                                       |
| `Low`             | Daily low                                        |
| `Close`           | Closing price                                    |
| `Volume`          | Shares traded                                    |
| `SMA_7`           | 7-day Simple Moving Average                      |
| `SMA_21`          | 21-day Simple Moving Average                     |
| `EMA_12`          | 12-day Exponential Moving Average                |
| `EMA_26`          | 26-day Exponential Moving Average                |
| `RSI_14`          | 14-day Relative Strength Index                   |
| `MACD`            | MACD line (EMA_12 − EMA_26)                      |
| `MACD_Signal`     | 9-day EMA of MACD                                |
| `Bollinger_Upper` | Upper Bollinger Band (SMA_21 + 2σ)               |
| `Bollinger_Lower` | Lower Bollinger Band (SMA_21 − 2σ)               |
| `Daily_Return`    | Day-over-day percentage return                   |
| `Volatility_7d`   | 7-day rolling standard deviation of returns      |
| `Next_Day_Close`  | **Target** — next trading day's closing price    |

---

### Features used
The model uses all 16 built-in technical indicators plus 8 engineered features:

| Engineered Feature | Description                                  |
|--------------------|----------------------------------------------|
| `HL_Range`         | High − Low (intraday volatility proxy)       |
| `OC_Change`        | Close − Open                                 |
| `Close_Lag1/2/5`   | Closing price 1, 2, and 5 days prior         |
| `SMA_Cross`        | SMA_7 − SMA_21 (crossover signal)            |
| `BB_Width`         | Bollinger Upper − Bollinger Lower (band width) |
| `Volume_Ratio`     | Daily volume ÷ 7-day average volume          |

### Model
- Algorithm: Linear Regression (scikit-learn)
- Scaler: StandardScaler applied per ticker
- Target: `Next_Day_Close` (pre-computed in dataset)
- Train / Test split: before 2024-01-01 → train; 2024–2026 → test

---

## Output Visualisations

| File                        | Description                                          |
|-----------------------------|------------------------------------------------------|
| `01_historical_prices.png`  | Close price history with SMA overlays + Bollinger Bands |
| `02_rsi.png`                | RSI-14 over time with overbought/oversold lines      |
| `03_predictions.png`        | Predicted vs actual next-day close (test set)        |
| `04_model_performance.png`  | MAE, RMSE, MAPE bar charts per ticker                |
| `05_r2_scores.png`          | R² score comparison across all tickers               |
| `06_residuals.png`          | Residual distribution histograms per ticker          |
| `07_feature_importance.png` | Feature coefficient magnitudes per ticker            |

---

## Getting Started

### 1. Install dependencies

```bash
pip install pandas numpy matplotlib scikit-learn
```

### 2. Download the dataset

Download `faang_stock_prices.csv` from [Kaggle](https://www.kaggle.com/datasets/vishardmehta/faang-stock-market-data-with-technical-indicators?resource=download) and place it in the project root.

### 3. Run the script

```bash
python faang_stock_predictor.py
```

All 7 charts are saved as `.png` files in the working directory, and a summary metrics table is printed to the console.

---

## Results

Verified on `faang_stock_prices.csv` (14,964 rows) — trained on 2016–2023, tested on 2024–2026:

```
============================================================
FINAL MODEL SUMMARY
============================================================
          MAE     RMSE      R2    MAPE
AAPL   2.5140   3.7201  0.9840  1.1662
AMZN   2.8413   3.9601  0.9734  1.4124
GOOGL  2.6018   3.6688  0.9946  1.3693
META   9.0515  13.3065  0.9831  1.5596
MSFT   4.3371   6.0276  0.9816  0.9998
NVDA   2.9130   3.9250  0.9888  2.3155
============================================================
```

All six tickers achieve **R² ≥ 0.97**, meaning the model explains over 97% of the variance in next-day closing prices. MAPE stays under 2.4% across the board.

META has the highest absolute error (MAE ~$9) due to its wider price range (~$150–$600) during the test period. NVDA has the highest MAPE (2.3%) reflecting elevated intraday volatility post-2023.

> **Note:** These strong metrics are expected for next-day price prediction using lagged price features. The model largely learns that tomorrow's price is close to today's. This is a valid and common baseline in financial ML.

---

This project is built for educational purposes only. Predictions should not be used for real investment decisions. Stock prices are influenced by countless unpredictable factors not captured in historical data alone.

