# 📈 AI-Powered Stock Market Intelligence Platform

An end-to-end machine learning pipeline that combines financial news sentiment analysis with technical stock indicators to predict next-day price direction — with full model explainability via SHAP.

**Live demo:** [stock-intel-platform.streamlit.app](https://stock-intel-platform.streamlit.app)


![Dashboard Screenshot](assets/dashboard_screenshot.png)
---

## Overview

This project collects real-time financial news and stock price data, applies a financial-domain sentiment model (FinBERT), engineers technical indicators, trains an XGBoost classifier, and explains every prediction using SHAP — all wrapped in an interactive Streamlit dashboard.

## Architecture

```
News API + Yahoo Finance
        │
        ▼
  Data Cleaning & Relevance Filtering
        │
        ▼
  FinBERT Sentiment Scoring
        │
        ▼
  Technical Indicator Engineering (MA5, MA20, RSI, Volatility)
        │
        ▼
  Feature Merge + Target Creation
        │
        ▼
  XGBoost Classifier (chronological train/test split)
        │
        ▼
  SHAP Explainability
        │
        ▼
  Streamlit Dashboard
```

## Tech Stack

- **Data collection:** NewsAPI, yfinance
- **NLP:** FinBERT (via Hugging Face Transformers) for financial sentiment analysis
- **ML:** XGBoost for binary classification (next-day up/down)
- **Explainability:** SHAP (TreeExplainer)
- **Dashboard:** Streamlit + Plotly
- **Language:** Python

## Features

- Automated news collection restricted to trusted financial sources (Reuters, Bloomberg, CNBC, MarketWatch, WSJ, etc.)
- Financial-domain sentiment scoring using a pretrained FinBERT model
- Technical indicator engineering: moving averages, RSI, daily returns, rolling volatility
- Chronological (non-leaking) train/test split appropriate for time-series data
- Per-prediction SHAP explanations showing exactly which features drove each prediction
- Interactive dashboard with company selector, price charts, sentiment trends, and live predictions
- Configurable company list via a single config file — adding a new company requires one line of code

## Setup

```bash
git clone <your-repo-url>
cd stock-intel-platform
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Add a NewsAPI key to `.env`:
```
NEWS_API_KEY=your_key_here
```

Run the full pipeline:
```bash
python -m src.collect.fetch_stocks
python -m src.collect.fetch_news
python -m src.preprocess.clean_text
python -m src.sentiment.sentiment_score
python -m src.features.build_stock_features
python -m src.features.merge_features
python -m src.model.train_model
```

Launch the dashboard:
```bash
streamlit run app/main.py
```

## Model Performance & Known Limitations

Being transparent about where this stands: the current model achieves accuracy close to a naive baseline (predicting the majority class), and ROC-AUC near 0.5. This is a genuine, documented finding, not an oversight — investigated via feature importance and SHAP analysis:

- **Sentiment data currently has near-zero feature importance.** This is because NewsAPI's free tier only provides ~2 weeks of historical news, while stock price history spans 2 years. As a result, ~95% of rows have no real sentiment signal (filled as neutral/zero), so the model correctly learned to disregard it.
- **Next-day price direction is a genuinely hard prediction target** — markets are close to efficient, and even well-built models in this space commonly land near-chance on this exact task. This aligns with established research in the space, not a flaw specific to this implementation.

**Planned next steps:** extend sentiment data coverage (paid news API tier or gradual historical accumulation), and/or reframe the prediction target (e.g. multi-day trend instead of single-day direction) to test whether that's more learnable given the available signal.

## Project Structure

```
stock-intel-platform/
├── data/
│   ├── raw/            # untouched fetched data (gitignored)
│   └── processed/       # cleaned data, final training set
├── src/
│   ├── collect/          # news + stock fetching
│   ├── preprocess/       # cleaning, relevance filtering
│   ├── sentiment/         # FinBERT scoring
│   ├── features/          # technical indicators, merging
│   ├── model/              # training + evaluation
│   ├── explain/             # SHAP
│   └── config.py            # single source of truth for tracked companies
├── app/
│   └── main.py               # Streamlit dashboard
└── requirements.txt
```

## Author

Yogesh Kumar

