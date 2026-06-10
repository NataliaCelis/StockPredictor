# =============================================================================
# FAANG+ Stock Price Predictor — Next-Day Close Forecasting
# Dataset: https://www.kaggle.com/datasets/vishardmehta/faang-stock-market-data-with-technical-indicators
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

# ── 1. LOAD & INSPECT ────────────────────────────────────────────────────────

df = pd.read_csv("faang_stock_prices.csv")
df.columns = df.columns.str.strip()
df["Date"]   = pd.to_datetime(df["Date"])
df["Ticker"] = df["Ticker"].str.strip()
df.sort_values(["Ticker", "Date"], inplace=True)
df.reset_index(drop=True, inplace=True)

print("Columns:", df.columns.tolist())
print("Shape:  ", df.shape)
print("Tickers:", sorted(df["Ticker"].unique()))

# ── 2. FEATURE ENGINEERING (no groupby.apply) ────────────────────────────────

chunks = []
for ticker, group in df.groupby("Ticker"):
    g = group.copy().reset_index(drop=True)

    g["HL_Range"]     = g["High"] - g["Low"]
    g["OC_Change"]    = g["Close"] - g["Open"]
    g["Close_Lag1"]   = g["Close"].shift(1)
    g["Close_Lag2"]   = g["Close"].shift(2)
    g["Close_Lag5"]   = g["Close"].shift(5)
    g["SMA_Cross"]    = g["SMA_7"] - g["SMA_21"]
    g["BB_Width"]     = g["Bollinger_Upper"] - g["Bollinger_Lower"]
    vol_ma7           = g["Volume"].rolling(7).mean().replace(0, np.nan)
    g["Volume_Ratio"] = g["Volume"] / vol_ma7

    chunks.append(g)

df = pd.concat(chunks, ignore_index=True)

print("Ticker column still present:", "Ticker" in df.columns)   # must be True
print("Sample:\n", df[["Date", "Ticker", "Close"]].head(3))

# ── 3. FEATURES & TARGET ─────────────────────────────────────────────────────

FEATURE_COLS = [
    "Open", "High", "Low", "Close", "Volume",
    "SMA_7", "SMA_21", "EMA_12", "EMA_26",
    "RSI_14", "MACD", "MACD_Signal",
    "Bollinger_Upper", "Bollinger_Lower",
    "Daily_Return", "Volatility_7d",
    "HL_Range", "OC_Change",
    "Close_Lag1", "Close_Lag2", "Close_Lag5",
    "SMA_Cross", "BB_Width", "Volume_Ratio",
]
TARGET = "Next_Day_Close"

df.dropna(subset=FEATURE_COLS + [TARGET], inplace=True)
df.reset_index(drop=True, inplace=True)

# ── 4. TRAIN / TEST PER TICKER ───────────────────────────────────────────────

TICKERS   = sorted(df["Ticker"].unique())
results   = {}
all_preds = []
SPLIT_DATE = "2024-01-01"

for ticker in TICKERS:
    tdf   = df[df["Ticker"] == ticker].copy()
    train = tdf[tdf["Date"] <  SPLIT_DATE]
    test  = tdf[tdf["Date"] >= SPLIT_DATE]

    if len(train) < 50 or len(test) < 10:
        print(f"[{ticker}] Not enough data — skipping.")
        continue

    X_train, y_train = train[FEATURE_COLS].values, train[TARGET].values
    X_test,  y_test  = test[FEATURE_COLS].values,  test[TARGET].values

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    model = LinearRegression()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    mae  = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2   = r2_score(y_test, preds)
    mape = np.mean(np.abs((y_test - preds) / y_test)) * 100

    results[ticker] = {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape,
                       "model": model, "scaler": scaler}

    pred_df = test[["Date", "Close", TARGET]].copy()
    pred_df.rename(columns={TARGET: "Actual"}, inplace=True)
    pred_df["Predicted"] = preds
    pred_df["Ticker"]    = ticker
    all_preds.append(pred_df)

    print(f"[{ticker}]  MAE={mae:.2f}  RMSE={rmse:.2f}  R²={r2:.4f}  MAPE={mape:.2f}%")

all_preds_df = pd.concat(all_preds, ignore_index=True)

# ── 5. VISUALISATIONS ────────────────────────────────────────────────────────

plt.rcParams.update({
    "figure.facecolor": "#0d1117", "axes.facecolor": "#0d1117",
    "axes.edgecolor":   "#30363d", "axes.labelcolor": "#e6edf3",
    "xtick.color":      "#8b949e", "ytick.color":     "#8b949e",
    "text.color":       "#e6edf3", "grid.color":      "#21262d",
    "grid.linestyle":   "--",      "legend.facecolor": "#161b22",
    "legend.edgecolor": "#30363d", "font.family":     "monospace",
})

COLORS = {
    "AAPL": "#58a6ff", "AMZN": "#f78166", "GOOGL": "#ffa657",
    "META": "#bc8cff", "MSFT": "#3fb950", "NVDA":  "#ff7b72",
}

def savefig(name):
    plt.savefig(name, dpi=150, bbox_inches="tight", facecolor="#0d1117")
    plt.close()
    print(f"Saved: {name}")

# 5a — Historical close + Bollinger Bands
fig, axes = plt.subplots(3, 2, figsize=(16, 12))
fig.suptitle("FAANG+ Historical Closing Prices (2016–2026)", fontsize=15, fontweight="bold")
for ax, ticker in zip(axes.flat, TICKERS):
    tdf = df[df["Ticker"] == ticker]
    ax.plot(tdf["Date"], tdf["Close"], color=COLORS[ticker], lw=0.9, label="Close")
    ax.plot(tdf["Date"], tdf["SMA_7"],  color="#ffffff", lw=0.6, alpha=0.4, label="SMA 7")
    ax.plot(tdf["Date"], tdf["SMA_21"], color="#ffd700", lw=0.6, alpha=0.4, label="SMA 21")
    ax.fill_between(tdf["Date"], tdf["Bollinger_Lower"], tdf["Bollinger_Upper"],
                    alpha=0.06, color=COLORS[ticker], label="Bollinger")
    ax.set_title(ticker, fontsize=12, fontweight="bold", color=COLORS[ticker])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc="upper left")
plt.tight_layout()
savefig("01_historical_prices.png")

# 5b — RSI
fig, axes = plt.subplots(3, 2, figsize=(16, 10))
fig.suptitle("RSI-14 Over Time", fontsize=14, fontweight="bold")
for ax, ticker in zip(axes.flat, TICKERS):
    tdf = df[df["Ticker"] == ticker]
    ax.plot(tdf["Date"], tdf["RSI_14"], color=COLORS[ticker], lw=0.8)
    ax.axhline(70, color="#f78166", lw=0.8, linestyle="--", label="Overbought (70)")
    ax.axhline(30, color="#3fb950", lw=0.8, linestyle="--", label="Oversold (30)")
    ax.set_ylim(0, 100)
    ax.set_title(ticker, fontsize=11, fontweight="bold", color=COLORS[ticker])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
plt.tight_layout()
savefig("02_rsi.png")

# 5c — Predicted vs Actual
fig, axes = plt.subplots(3, 2, figsize=(16, 12))
fig.suptitle("Predicted vs Actual Next-Day Close (Test Set 2024–2026)",
             fontsize=14, fontweight="bold")
for ax, ticker in zip(axes.flat, TICKERS):
    if ticker not in results:
        ax.set_visible(False); continue
    tp = all_preds_df[all_preds_df["Ticker"] == ticker]
    ax.plot(tp["Date"], tp["Actual"],    color=COLORS[ticker], lw=1.2, label="Actual")
    ax.plot(tp["Date"], tp["Predicted"], color="#ffd700", lw=0.9, ls="--", label="Predicted")
    ax.set_title(f"{ticker}  |  R²={results[ticker]['R2']:.4f}",
                 fontsize=11, fontweight="bold", color=COLORS[ticker])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
plt.tight_layout()
savefig("03_predictions.png")

# 5d — MAE / RMSE / MAPE bars
metrics_df = pd.DataFrame(results).T[["MAE", "RMSE", "R2", "MAPE"]].astype(float)
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Model Performance Metrics", fontsize=14, fontweight="bold")
for ax, col, label in zip(axes,
                          ["MAE", "RMSE", "MAPE"],
                          ["Mean Absolute Error ($)", "Root Mean Squared Error ($)", "MAPE (%)"]):
    bars = ax.bar(metrics_df.index, metrics_df[col],
                  color=[COLORS[t] for t in metrics_df.index],
                  edgecolor="#30363d", lw=0.8)
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9, color="#e6edf3")
    ax.set_title(label, fontsize=11)
    ax.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
savefig("04_model_performance.png")

# 5e — R² scores
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.barh(metrics_df.index, metrics_df["R2"],
               color=[COLORS[t] for t in metrics_df.index],
               edgecolor="#30363d", lw=0.8, height=0.55)
ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=10, color="#e6edf3")
ax.axvline(1.0, color="#ffd700", ls="--", lw=0.8, label="Perfect R²=1")
ax.set_xlim(0, 1.08)
ax.set_title("R² Score per Ticker (Test Set)", fontsize=13, fontweight="bold")
ax.set_xlabel("R² Score")
ax.grid(True, axis="x", alpha=0.3)
ax.legend()
plt.tight_layout()
savefig("05_r2_scores.png")

# 5f — Residuals
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle("Residual Distribution (Actual − Predicted)", fontsize=13, fontweight="bold")
for ax, ticker in zip(axes.flat, TICKERS):
    if ticker not in results:
        ax.set_visible(False); continue
    tp = all_preds_df[all_preds_df["Ticker"] == ticker]
    residuals = tp["Actual"].values - tp["Predicted"].values
    ax.hist(residuals, bins=40, color=COLORS[ticker], edgecolor="#0d1117", alpha=0.85)
    ax.axvline(0, color="#ffd700", lw=1.2, ls="--")
    ax.set_title(ticker, fontsize=11, color=COLORS[ticker], fontweight="bold")
    ax.set_xlabel("Residual ($)")
    ax.grid(True, alpha=0.3)
plt.tight_layout()
savefig("06_residuals.png")

# 5g — Feature importance
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Feature Importances (|Coefficients|)", fontsize=13, fontweight="bold")
for ax, ticker in zip(axes.flat, TICKERS):
    if ticker not in results:
        ax.set_visible(False); continue
    coefs = pd.Series(np.abs(results[ticker]["model"].coef_),
                      index=FEATURE_COLS).sort_values(ascending=True)
    ax.barh(coefs.index, coefs.values,
            color=COLORS[ticker], edgecolor="#0d1117", alpha=0.85, height=0.7)
    ax.set_title(ticker, fontsize=11, color=COLORS[ticker], fontweight="bold")
    ax.set_xlabel("|Coefficient|")
    ax.grid(True, axis="x", alpha=0.3)
plt.tight_layout()
savefig("07_feature_importance.png")

# ── 6. SUMMARY ───────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("FINAL MODEL SUMMARY")
print("="*60)
print(metrics_df.round(4).to_string())
print("="*60)