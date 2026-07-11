import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

MODEL_NAME = "ProsusAI/finbert"

print("Loading FinBERT model (first run downloads it, later runs use cache)...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()  # inference mode, not training mode

# FinBERT's output label order
LABELS = ["positive", "negative", "neutral"]


def score_headline(text: str) -> dict:
    """
    Run one headline through FinBERT.
    Returns probabilities for positive/negative/neutral + a combined score.
    """
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=64)

    with torch.no_grad():  # no gradient tracking needed, we're not training
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=1)[0]

    prob_dict = {label: probs[i].item() for i, label in enumerate(LABELS)}
    prob_dict["sentiment_score"] = prob_dict["positive"] - prob_dict["negative"]

    return prob_dict


def score_all_news():
    df = pd.read_csv("data/processed/news_cleaned.csv")

    results = []
    for i, row in df.iterrows():
        scores = score_headline(row["headline_clean"])
        results.append(scores)
        if i % 10 == 0:
            print(f"Scored {i+1}/{len(df)} headlines...")

    scores_df = pd.DataFrame(results)
    combined = pd.concat([df, scores_df], axis=1)

    combined.to_csv("data/processed/news_with_sentiment.csv", index=False)
    print(f"Saved -> data/processed/news_with_sentiment.csv")
    return combined


def aggregate_daily_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate per-article sentiment scores into one score per company per day.
    """
    daily = (
        df.groupby(["date", "company"])
        .agg(
            daily_sentiment_score=("sentiment_score", "mean"),
            article_count=("sentiment_score", "count"),
        )
        .reset_index()
    )
    return daily


if __name__ == "__main__":
    scored = score_all_news()
    daily_sentiment = aggregate_daily_sentiment(scored)
    daily_sentiment.to_csv("data/processed/daily_sentiment.csv", index=False)
    print(f"Saved {len(daily_sentiment)} daily sentiment rows -> data/processed/daily_sentiment.csv")

if __name__ == "__main__":
    score_all_news()