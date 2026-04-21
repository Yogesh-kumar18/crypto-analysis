import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os




if not os.path.exists("output/plots"):
    os.makedirs("output/plots")

print("Starting analysis...\n")


# Load data

print("Loading datasets...")

trades_df = pd.read_csv("data/historical_data.csv")
sentiment_df = pd.read_csv("data/fear_greed_index.csv")

# Clean column names (remove spaces, lowercase)
trades_df.columns = trades_df.columns.str.strip().str.lower()
sentiment_df.columns = sentiment_df.columns.str.strip().str.lower()

print("Trade columns:", list(trades_df.columns))
print("Sentiment columns:", list(sentiment_df.columns))

#identifying required columns...

# time column in trades
trade_time_col = None
for col in trades_df.columns:
    if "time" in col:
        trade_time_col = col
        break

if trade_time_col is None:
    raise Exception("Time column not found in trades dataset")

# date column in sentiment
sentiment_date_col = None
for col in sentiment_df.columns:
    if "date" in col:
        sentiment_date_col = col
        break

if sentiment_date_col is None:
    raise Exception("Date column not found in sentiment dataset")

# sentiment label column
sentiment_label_col = None
for col in sentiment_df.columns:
    if "class" in col or "fear" in col:
        sentiment_label_col = col
        break

if sentiment_label_col is None:
    raise Exception("Classification column not found")

# pnl column
pnl_col = None
for col in trades_df.columns:
    if "pnl" in col:
        pnl_col = col
        break

if pnl_col is None:
    raise Exception("PnL column not found")

# leverage (optional)
leverage_col = None
for col in trades_df.columns:
    if "lev" in col:
        leverage_col = col
        break

#data cleaning
print("\nCleaning data...")

trades_df["time"] = pd.to_datetime(trades_df[trade_time_col], errors="coerce")
sentiment_df["date"] = pd.to_datetime(sentiment_df[sentiment_date_col], errors="coerce")

# remove invalid rows
trades_df = trades_df.dropna(subset=["time"])
sentiment_df = sentiment_df.dropna(subset=["date", sentiment_label_col])

# keep only date
trades_df["date"] = trades_df["time"].dt.date
sentiment_df["date"] = sentiment_df["date"].dt.date


# Merge datasets

print("Merging datasets...")

merged_df = pd.merge(trades_df, sentiment_df, on="date", how="inner")


# Feature creation

merged_df["closed_pnl"] = merged_df[pnl_col]
merged_df["is_profit"] = merged_df["closed_pnl"] > 0

#analysis
print("Running analysis...")

avg_profit = merged_df.groupby(sentiment_label_col)["closed_pnl"].mean()
trade_count = merged_df[sentiment_label_col].value_counts()
win_rate = merged_df.groupby(sentiment_label_col)["is_profit"].mean()

if leverage_col:
    avg_leverage = merged_df.groupby(sentiment_label_col)[leverage_col].mean()
else:
    avg_leverage = None

#reports saves here
print("Saving report...")

with open("output/report.txt", "w") as f:
    f.write("Trading vs Market Sentiment Analysis\n\n")

    f.write("Average Profit:\n")
    f.write(str(avg_profit) + "\n\n")

    f.write("Trade Count:\n")
    f.write(str(trade_count) + "\n\n")

    f.write("Win Rate:\n")
    f.write(str(win_rate) + "\n\n")

    if avg_leverage is not None:
        f.write("Average Leverage:\n")
        f.write(str(avg_leverage) + "\n\n")

print("Report saved.\n")

#plots

print("Creating visualizations...")

plt.figure()
sns.boxplot(x=sentiment_label_col, y="closed_pnl", data=merged_df)
plt.title("Profit Distribution by Market Sentiment")
plt.savefig("output/plots/profit_distribution.png")

plt.figure()
win_rate.plot(kind="bar")
plt.title("Win Rate by Sentiment")
plt.savefig("output/plots/win_rate.png")

plt.figure()
trade_count.plot(kind="bar")
plt.title("Number of Trades")
plt.savefig("output/plots/trade_count.png")

if avg_leverage is not None:
    plt.figure()
    avg_leverage.plot(kind="bar")
    plt.title("Average Leverage")
    plt.savefig("output/plots/leverage.png")

print("Plots saved.\n")

# summary
print("==== Summary ====\n")

print("Average Profit:\n", avg_profit)
print("\nWin Rate:\n", win_rate)

top_sentiment = avg_profit.idxmax()

print(f"\nBetter performance observed during: {top_sentiment}")

print("\nDone.")