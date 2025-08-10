import yfinance as yf
import os

def fetch_data(tickers, start, end, save_path="../data/"):
    os.makedirs(save_path, exist_ok=True)
    for ticker in tickers:
        print(f"Fetching {ticker}...")
        df = yf.download(ticker, start=start, end=end)
        df.to_csv(f"{save_path}{ticker}.csv")
    print("✅ Data download complete.")

if __name__ == "__main__":
    fetch_data(["TSLA", "BND", "SPY"], "2015-07-01", "2025-07-31")
