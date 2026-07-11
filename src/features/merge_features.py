import pandas as pd

# Map full company names (used in sentiment data) to tickers (used in stock data)
# COMPANY_TO_TICKER = {
#     "Apple": "AAPL",
#     "Tesla": "TSLA",
#     "Microsoft": "MSFT",
# }
from src.config import COMPANIES as COMPANY_TO_TICKER

def merge_stock_and_sentiment() -> pd.DataFrame:
    stock_df = pd.read_csv("data/processed/stock_features.csv")
    sentiment_df = pd.read_csv("data/processed/daily_sentiment.csv")

    # Standardize dates to same format
    stock_df["Date"] = pd.to_datetime(stock_df["Date"]).dt.date
    sentiment_df["date"] = pd.to_datetime(sentiment_df["date"]).dt.date

    # Map sentiment's full company name to ticker so both sides match
    sentiment_df["ticker"] = sentiment_df["company"].map(COMPANY_TO_TICKER)

    # Merge: left join so we keep all stock rows, even days with no news
    merged = stock_df.merge(
        sentiment_df[["date", "ticker", "daily_sentiment_score", "article_count"]],
        left_on=["Date", "company"],
        right_on=["date", "ticker"],
        how="left",
    )

    # Days with no news: fill sentiment as neutral (0), article_count as 0
    merged["daily_sentiment_score"] = merged["daily_sentiment_score"].fillna(0)
    merged["article_count"] = merged["article_count"].fillna(0)

    # Drop redundant merge columns
    merged = merged.drop(columns=["date", "ticker"])

    return merged


def create_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Target = 1 if tomorrow's close > today's close, else 0.
    Computed per company since each has its own price sequence.
    """
    df = df.sort_values(["company", "Date"]).reset_index(drop=True)

    df["next_close"] = df.groupby("company")["Close"].shift(-1)
    df["target"] = (df["next_close"] > df["Close"]).astype(int)

    # Last day per company has no "tomorrow" — drop it, target is meaningless
    df = df.dropna(subset=["next_close"])

    return df


if __name__ == "__main__":
    merged = merge_stock_and_sentiment()
    final = create_target(merged)

    # Drop rows with NaN in technical indicators (the warm-up period)
    before = len(final)
    final = final.dropna(subset=["MA5", "MA20", "RSI", "daily_return", "volatility"])
    after = len(final)
    print(f"Dropped {before - after} warm-up rows with incomplete indicators")

    final.to_csv("data/processed/final_features.csv", index=False)
    print(f"Saved {len(final)} rows -> data/processed/final_features.csv")
    print(f"Target distribution:\n{final['target'].value_counts()}")