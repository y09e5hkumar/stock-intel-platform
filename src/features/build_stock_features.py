import pandas as pd
import glob
import os
from src.config import TICKERS

def load_stock_data(ticker: str) -> pd.DataFrame:
    """Load raw OHLCV CSV for a ticker."""
    df = pd.read_csv(f"data/raw/stocks/{ticker}.csv")
    df["Date"] = pd.to_datetime(df["Date"], utc=True).dt.tz_localize(None)
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add moving averages, RSI, daily return, and volatility to OHLCV data.
    """
    df = df.copy()

    # Moving averages
    df["MA5"] = df["Close"].rolling(window=5).mean()
    df["MA20"] = df["Close"].rolling(window=20).mean()

    # Daily return (% change from previous day)
    df["daily_return"] = df["Close"].pct_change()

    # Volatility: rolling std deviation of daily returns over 5 days
    df["volatility"] = df["daily_return"].rolling(window=5).std()

    # RSI (Relative Strength Index), 14-day standard period
    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=14).mean()
    avg_loss = loss.rolling(window=14).mean()
    rs = avg_gain / avg_loss
    df["RSI"] = 100 - (100 / (1 + rs))

    return df


def build_features_for_ticker(ticker: str) -> pd.DataFrame:
    df = load_stock_data(ticker)
    df = add_technical_indicators(df)
    df["company"] = ticker
    return df


if __name__ == "__main__":
    # tickers = ["AAPL", "TSLA", "MSFT"]
    tickers = TICKERS

    os.makedirs("data/processed", exist_ok=True)
    all_features = []

    for ticker in tickers:
        df = build_features_for_ticker(ticker)
        print(f"{ticker}: {len(df)} rows, {df['RSI'].notna().sum()} rows with valid RSI")
        all_features.append(df)

    combined = pd.concat(all_features, ignore_index=True)
    combined.to_csv("data/processed/stock_features.csv", index=False)
    print(f"Saved -> data/processed/stock_features.csv")