import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller

def load_data(ticker, path="../data/"):
    return pd.read_csv(f"{path}{ticker}.csv", parse_dates=["Date"], index_col="Date")

def preprocess(df):
    df = df.dropna()
    df["Daily Return"] = df["Adj Close"].pct_change()
    df["Volatility"] = df["Daily Return"].rolling(window=21).std()
    return df

def adf_test(series):
    result = adfuller(series.dropna())
    return {"ADF Statistic": result[0], "p-value": result[1]}

def plot_closing_price(df, ticker):
    plt.figure(figsize=(10,4))
    plt.plot(df["Adj Close"], label=f"{ticker} Adj Close")
    plt.title(f"{ticker} Closing Price Over Time")
    plt.legend()
    plt.show()

def plot_daily_return_hist(df, ticker):
    plt.figure(figsize=(10,4))
    sns.histplot(df["Daily Return"].dropna(), bins=100, kde=True)
    plt.title(f"{ticker} Daily Return Distribution")
    plt.show()
