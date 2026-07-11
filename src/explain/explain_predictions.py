import pandas as pd
import shap
import joblib

FEATURE_COLUMNS = [
    "Close", "Volume", "MA5", "MA20", "RSI",
    "daily_return", "volatility", "daily_sentiment_score", "article_count",
]

def load_model_and_data():
    model = joblib.load("data/model/xgb_model.pkl")
    df = pd.read_csv("data/processed/final_features.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return model, df


def explain_single_prediction(model, df: pd.DataFrame, row_index: int):
    """
    Explain one specific prediction using SHAP.
    """
    explainer = shap.TreeExplainer(model)

    row = df.iloc[[row_index]]
    X_row = row[FEATURE_COLUMNS]

    shap_values = explainer.shap_values(X_row)
    prediction = model.predict(X_row)[0]
    probability = model.predict_proba(X_row)[0][1]

    print(f"\n--- Explaining prediction for {row['company'].values[0]} on {row['Date'].values[0]} ---")
    print(f"Predicted: {'UP' if prediction == 1 else 'DOWN'} (confidence: {probability:.2%})")
    print(f"Actual outcome: {'UP' if row['target'].values[0] == 1 else 'DOWN'}")

    contributions = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "value": X_row.values[0],
        "shap_contribution": shap_values[0],
    }).sort_values("shap_contribution", key=abs, ascending=False)

    print("\nTop feature contributions (positive = pushed toward UP):")
    print(contributions.to_string(index=False))

    return contributions


if __name__ == "__main__":
    model, df = load_model_and_data()

    # Explain the most recent prediction as an example
    last_index = len(df) - 1
    explain_single_prediction(model, df, last_index)