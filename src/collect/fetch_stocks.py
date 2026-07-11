import yfinance as yf
import os

def fetch_stock_data(ticker: str, period: str = "2y", interval: str = "1d"):
    """
    Fetch historical OHLCV data for a given stock ticker.
    
    ticker: e.g. "AAPL", "TSLA"
    period: how far back — "1mo", "6mo", "1y", "2y"
    interval: "1d" for daily candles
    """
    stock = yf.Ticker(ticker)
    df = stock.history(period=period, interval=interval)
    
    # Save raw data
    os.makedirs("data/raw/stocks", exist_ok=True)
    save_path = f"data/raw/stocks/{ticker}.csv"
    df.to_csv(save_path)
    
    print(f"Saved {len(df)} rows for {ticker} -> {save_path}")
    return df

if __name__ == "__main__":
    #tickers = ["AAPL", "TSLA", "MSFT"]
    from src.config import TICKERS
    ...
    tickers = TICKERS
    for t in tickers:
        fetch_stock_data(t)