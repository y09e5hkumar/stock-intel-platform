import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)
import joblib
import os

FEATURE_COLUMNS = [
    "Close", "Volume", "MA5", "MA20", "RSI",
    "daily_return", "volatility", "daily_sentiment_score", "article_count",
]

def load_data():
    df = pd.read_csv("data/processed/final_features.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df

def show_feature_importance(model, feature_columns):
    importance = model.feature_importances_
    importance_df = pd.DataFrame({
        "feature": feature_columns,
        "importance": importance
    }).sort_values("importance", ascending=False)

    print("\n--- Feature Importance ---")
    print(importance_df.to_string(index=False))



def chronological_split(df: pd.DataFrame, test_ratio: float = 0.2):
    """
    Split by date, not randomly — train on earlier days, test on later days.
    """
    split_idx = int(len(df) * (1 - test_ratio))
    split_date = df.iloc[split_idx]["Date"]

    train_df = df[df["Date"] < split_date]
    test_df = df[df["Date"] >= split_date]

    print(f"Train: {len(train_df)} rows (up to {train_df['Date'].max().date()})")
    print(f"Test:  {len(test_df)} rows (from {test_df['Date'].min().date()})")

    return train_df, test_df


def train_and_evaluate():
    df = load_data()
    train_df, test_df = chronological_split(df)

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df["target"]
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df["target"]

    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    print("\n--- Evaluation on test set ---")
    print(f"Accuracy:  {accuracy_score(y_test, preds):.3f}")
    print(f"Precision: {precision_score(y_test, preds):.3f}")
    print(f"Recall:    {recall_score(y_test, preds):.3f}")
    print(f"F1 Score:  {f1_score(y_test, preds):.3f}")
    print(f"ROC-AUC:   {roc_auc_score(y_test, probs):.3f}")

    # Baseline comparison: what if we always predicted the majority class?
    majority_class = y_train.mode()[0]
    baseline_acc = (y_test == majority_class).mean()
    print(f"\nBaseline (always predict {majority_class}): {baseline_acc:.3f} accuracy")

    os.makedirs("data/model", exist_ok=True)
    joblib.dump(model, "data/model/xgb_model.pkl")
    print("\nSaved model -> data/model/xgb_model.pkl")

    show_feature_importance(model, FEATURE_COLUMNS)

    return model, X_test, y_test, test_df



if __name__ == "__main__":
    train_and_evaluate()