import os

# Pin native thread pools to 1 before torch/xgboost/shap load their OpenMP
# runtimes. Without this, importing torch alongside shap's TreeExplainer
# segfaults (or deadlocks) on macOS due to conflicting bundled libomp copies.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf
from datetime import datetime, timedelta




# ==========================================
# PAGE CONFIGURATION & STYLING
# ==========================================
st.set_page_config(
    page_title="AI Stock Intelligence Platform",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Premium Dark Financial Theme CSS
CUSTOM_CSS = """
<style>
    /* Dark Theme Core Variables */
    :root {
        --bg-primary: #0b0e14;
        --bg-secondary: #131822;
        --bg-card: rgba(21, 27, 38, 0.7);
        --border-color: rgba(255, 255, 255, 0.08);
        --accent-cyan: #00f2fe;
        --accent-blue: #4facfe;
        --accent-green: #10b981;
        --accent-red: #ef4444;
        --accent-gold: #f59e0b;
        --text-muted: #9ca3af;
    }

    /* Global styling */
    .stApp {
        background-color: var(--bg-primary);
        color: #e5e7eb;
    }
    
    /* Header banner */
    .app-header {
        background: linear-gradient(135deg, rgba(19, 24, 34, 0.9) 0%, rgba(30, 41, 59, 0.8) 100%);
        border: 1px solid var(--border-color);
        border-radius: 16px;
        padding: 24px 32px;
        margin-bottom: 24px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
        backdrop-filter: blur(12px);
    }
    .app-header h1 {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00f2fe 0%, #4facfe 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 6px 0;
    }
    .app-header p {
        color: var(--text-muted);
        font-size: 1.05rem;
        margin: 0;
    }

    /* Live indicator pulse */
    @keyframes live-pulse {
        0% { opacity: 1; }
        50% { opacity: 0.4; }
        100% { opacity: 1; }
    }
    .live-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #10b981;
        margin-right: 6px;
        animation: live-pulse 1.5s infinite;
    }
    .live-badge {
        display: inline-flex;
        align-items: center;
        padding: 4px 12px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        background: rgba(16, 185, 129, 0.12);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    .static-badge {
        display: inline-flex;
        align-items: center;
        padding: 4px 12px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        background: rgba(156, 163, 175, 0.12);
        color: #9ca3af;
        border: 1px solid rgba(156, 163, 175, 0.3);
    }

    /* Metric Cards */
    .metric-card {
        background: var(--bg-card);
        border: 1px solid var(--border-color);
        border-radius: 14px;
        padding: 18px;
        margin-bottom: 12px;
        backdrop-filter: blur(10px);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .metric-card:hover {
        border-color: rgba(0, 242, 254, 0.3);
        transform: translateY(-2px);
    }
    .metric-title {
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--text-muted);
        margin-bottom: 6px;
    }
    .metric-value {
        font-size: 1.7rem;
        font-weight: 700;
        color: #ffffff;
    }
    .metric-sub {
        font-size: 0.85rem;
        font-weight: 500;
        margin-top: 4px;
    }
    
    /* Badges */
    .badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .badge-bullish {
        background: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.4);
    }
    .badge-bearish {
        background: rgba(239, 68, 68, 0.15);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.4);
    }
    .badge-neutral {
        background: rgba(156, 163, 175, 0.15);
        color: #d1d5db;
        border: 1px solid rgba(156, 163, 175, 0.4);
    }

    /* News Card */
    .news-card {
        background: var(--bg-card);
        border: 1px solid var(--border-color);
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 14px;
        backdrop-filter: blur(8px);
    }
    .news-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 8px;
    }
    .news-source {
        font-size: 0.8rem;
        font-weight: 600;
        color: var(--accent-cyan);
    }
    .news-date {
        font-size: 0.8rem;
        color: var(--text-muted);
    }
    .news-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #f3f4f6;
        margin-bottom: 8px;
        line-height: 1.4;
    }
    .news-desc {
        font-size: 0.9rem;
        color: #9ca3af;
        margin-bottom: 12px;
        line-height: 1.4;
    }

    /* Tabs Override */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: var(--bg-secondary);
        padding: 6px;
        border-radius: 12px;
        border: 1px solid var(--border-color);
    }
    .stTabs [data-baseweb="tab"] {
        height: 44px;
        border-radius: 8px;
        color: var(--text-muted);
        font-weight: 600;
        font-size: 0.95rem;
        border: none;
        padding: 0 18px;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(0, 242, 254, 0.2) 0%, rgba(79, 172, 254, 0.2) 100%);
        color: #ffffff !important;
        border: 1px solid rgba(0, 242, 254, 0.4);
    }

    /* Hide Streamlit Image Fullscreen / Action Toolbar */
    button[title="View fullscreen"] {
        display: none !important;
    }
    [data-testid="stImage"] button {
        display: none !important;
    }
    [data-testid="stImageHover"] {
        display: none !important;
    }
    [data-testid="stElementToolbar"] {
        display: none !important;
    }

    /* Hide Plotly Modebar by default, show ONLY on chart hover */
    .js-plotly-plot .plotly .modebar {
        opacity: 0 !important;
        visibility: hidden !important;
        transition: opacity 0.2s ease-in-out, visibility 0.2s ease-in-out !important;
    }
    .js-plotly-plot:hover .plotly .modebar,
    .stPlotlyChart:hover .plotly .modebar,
    [data-testid="stPlotlyChart"]:hover .plotly .modebar {
        opacity: 1 !important;
        visibility: visible !important;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)









# ==========================================
# CONSTANTS & RESOURCE LOADERS
# ==========================================
FEATURE_COLUMNS = [
    "Close", "Volume", "MA5", "MA20", "RSI",
    "daily_return", "volatility", "daily_sentiment_score", "article_count"
]

FINBERT_MODEL_NAME = "ProsusAI/finbert"

# Ticker-to-company mapping for curated & popular stocks
# NSE tickers use the ".NS" suffix that yfinance requires for Indian equities.
POPULAR_STOCKS = {
    "RELIANCE.NS": "Reliance Industries",
    "TCS.NS": "Tata Consultancy Services",
    "HDFCBANK.NS": "HDFC Bank",
    "INFY.NS": "Infosys",
    "ICICIBANK.NS": "ICICI Bank",
    "SBIN.NS": "State Bank of India",
    "BHARTIARTL.NS": "Bharti Airtel",
    "ITC.NS": "ITC",
    "LT.NS": "Larsen & Toubro",
    "HINDUNILVR.NS": "Hindustan Unilever",
    "KOTAKBANK.NS": "Kotak Mahindra Bank",
    "BAJFINANCE.NS": "Bajaj Finance",
    "MARUTI.NS": "Maruti Suzuki",
    "ADANIENT.NS": "Adani Enterprises",
    "TATAMOTORS.NS": "Tata Motors",
    "SUNPHARMA.NS": "Sun Pharma",
    "^NSEI": "Nifty 50",
    "^BSESN": "BSE Sensex",
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "NVDA": "NVIDIA",
    "TSLA": "Tesla",
    "GOOGL": "Alphabet / Google",
    "AMZN": "Amazon",
    "META": "Meta Platforms",
    "AMD": "AMD",
    "NFLX": "Netflix",
    "PLTR": "Palantir",
    "SPY": "S&P 500 ETF",
    "QQQ": "Invesco QQQ",
}



def get_company_display_name(ticker: str) -> str:
    return POPULAR_STOCKS.get(ticker, ticker)

def get_currency_symbol(ticker: str) -> str:
    """NSE/BSE tickers and Indian indices are quoted in INR; everything else in USD."""
    if ticker.endswith((".NS", ".BO")) or ticker in ("^NSEI", "^BSESN"):
        return "₹"
    return "$"

def _compute_rsi(series, period=14):
    """Compute RSI using Wilder's exponential smoothing."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    rs = avg_gain / (avg_loss + 1e-10)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50.0)

@st.cache_data
def load_processed_data():
    """Load the historical processed CSV data."""
    df = pd.read_csv("data/processed/final_features.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date")

@st.cache_data(ttl=180)  # Cache live market data for 3 minutes
def fetch_live_market_and_news(ticker: str, hist_end_date_str: str):
    """
    Fetch live market prices and recent news for ticker from yfinance.
    Computes new trading rows that occurred after historical dataset end date.
    """
    hist_end = pd.to_datetime(hist_end_date_str)
    fetch_start = hist_end - timedelta(days=35)
    
    stock = yf.Ticker(ticker)
    live_df = stock.history(start=fetch_start.strftime("%Y-%m-%d"), auto_adjust=False)
    
    new_rows = pd.DataFrame()
    if not live_df.empty:
        live_df = live_df.reset_index()
        live_df["Date"] = pd.to_datetime(live_df["Date"]).dt.tz_localize(None)
        
        for col in ["Open", "High", "Low", "Close", "Volume", "Dividends", "Stock Splits"]:
            if col not in live_df.columns:
                live_df[col] = 0.0
                
        new_rows = live_df[live_df["Date"] > hist_end].copy()
        if not new_rows.empty:
            new_rows["company"] = ticker
            new_rows["next_close"] = np.nan
            new_rows["target"] = np.nan
            new_rows["daily_sentiment_score"] = 0.0
            new_rows["article_count"] = 0.0
    
    # Fetch live headlines
    live_news_records = []
    try:
        raw_news = stock.news or []
        for item in raw_news[:6]:
            content = item.get("content", {}) if isinstance(item, dict) else {}
            title = content.get("title") or item.get("title", "")
            summary = content.get("summary") or item.get("summary", "")
            pub_date = content.get("pubDate") or item.get("pubDate", "")
            provider_info = content.get("provider", {})
            provider = provider_info.get("displayName", "Market Wire") if isinstance(provider_info, dict) else "Market Wire"
            
            if title:
                live_news_records.append({
                    "date": pd.to_datetime(pub_date).strftime("%Y-%m-%d %H:%M") if pub_date else datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "company": ticker,
                    "headline_clean": title,
                    "description_clean": summary,
                    "source": provider,
                    "is_live": True
                })
    except Exception:
        pass
        
    return new_rows, live_news_records, datetime.now()

@st.cache_data(ttl=180)
def fetch_full_ticker_data(ticker: str):
    """
    Fetch up to 2 years of daily data for any ticker symbol via yfinance,
    computing all standard feature columns dynamically.
    """
    stock = yf.Ticker(ticker)
    df = stock.history(period="2y", auto_adjust=False)
    if df.empty:
        return pd.DataFrame(), []
    
    df = df.reset_index()
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    for col in ["Open", "High", "Low", "Close", "Volume", "Dividends", "Stock Splits"]:
        if col not in df.columns:
            df[col] = 0.0
            
    df["MA5"] = df["Close"].rolling(5, min_periods=1).mean()
    df["MA20"] = df["Close"].rolling(20, min_periods=1).mean()
    df["daily_return"] = df["Close"].pct_change().fillna(0)
    df["volatility"] = df["daily_return"].rolling(20, min_periods=1).std().fillna(0.01)
    df["RSI"] = _compute_rsi(df["Close"], 14)
    df["daily_sentiment_score"] = 0.0
    df["article_count"] = 0.0
    df["company"] = ticker
    df["next_close"] = np.nan
    df["target"] = np.nan

    news_records = []
    try:
        raw_news = stock.news or []
        for item in raw_news[:6]:
            content = item.get("content", {}) if isinstance(item, dict) else {}
            title = content.get("title") or item.get("title", "")
            summary = content.get("summary") or item.get("summary", "")
            pub_date = content.get("pubDate") or item.get("pubDate", "")
            provider_info = content.get("provider", {})
            provider = provider_info.get("displayName", "Market Wire") if isinstance(provider_info, dict) else "Market Wire"
            if title:
                news_records.append({
                    "date": pd.to_datetime(pub_date).strftime("%Y-%m-%d %H:%M") if pub_date else datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "company": ticker,
                    "headline_clean": title,
                    "description_clean": summary,
                    "source": provider,
                    "is_live": True
                })
    except Exception:
        pass

    return df, news_records

@st.cache_data
def load_news_data():
    if os.path.exists("data/processed/news_with_sentiment.csv"):
        df = pd.read_csv("data/processed/news_with_sentiment.csv")
        df["date"] = pd.to_datetime(df["date"])
        return df.sort_values("date", ascending=False)
    return pd.DataFrame()

@st.cache_resource
def load_xgb_model():
    return joblib.load("data/model/xgb_model.pkl")

@st.cache_resource
def load_finbert():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tokenizer = AutoTokenizer.from_pretrained(FINBERT_MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(FINBERT_MODEL_NAME)
    model.eval()
    return tokenizer, model

def analyze_text_finbert(text: str, tokenizer, model) -> dict:
    labels = ["positive", "negative", "neutral"]
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=1)[0]
    
    prob_dict = {label: probs[i].item() for i, label in enumerate(labels)}
    prob_dict["sentiment_score"] = prob_dict["positive"] - prob_dict["negative"]
    return prob_dict

def merge_historical_and_live(hist_df, live_df, ticker):
    """Merge historical CSV data with live yfinance data for a given ticker."""
    company_hist = hist_df[hist_df["company"] == ticker].copy()
    
    if live_df.empty:
        return company_hist
    
    # Align columns
    common_cols = [c for c in company_hist.columns if c in live_df.columns]
    live_aligned = live_df[common_cols].copy()
    
    for col in company_hist.columns:
        if col not in live_aligned.columns:
            live_aligned[col] = np.nan
    
    merged = pd.concat([company_hist, live_aligned], ignore_index=True)
    merged = merged.drop_duplicates(subset=["Date"], keep="last")
    merged = merged.sort_values("Date").reset_index(drop=True)
    
    # Recompute rolling indicators over the full merged series
    merged["MA5"] = merged["Close"].rolling(window=5, min_periods=1).mean()
    merged["MA20"] = merged["Close"].rolling(window=20, min_periods=1).mean()
    merged["daily_return"] = merged["Close"].pct_change().fillna(0)
    merged["volatility"] = merged["daily_return"].rolling(window=20, min_periods=1).std().fillna(0.01)
    merged["RSI"] = _compute_rsi(merged["Close"], period=14)
    
    return merged

# Load datasets and model
df_all = load_processed_data()
df_news_all = load_news_data()
model = load_xgb_model()
explainer = shap.TreeExplainer(model)

# torch is imported here (after the SHAP explainer is built) because importing
# it before shap.TreeExplainer() segfaults with this torch/shap build combo.
# Runs at true module scope (not inside a cache_resource function) so it's
# bound every script rerun, cache hit or not.
import torch
torch.set_num_threads(1)








# ==========================================
# SIDEBAR CONTROLS
# ==========================================
st.sidebar.image("LOGO/logo.png", width="stretch")

# Multi-Stock Selector & Custom Ticker Option
stock_options = list(POPULAR_STOCKS.keys()) + ["CUSTOM"]
stock_choice = st.sidebar.selectbox(
    "Select Tracked Stock",
    options=stock_options,
    format_func=lambda x: f"{x} — {POPULAR_STOCKS[x]}" if x in POPULAR_STOCKS else "Custom Stock Ticker...",
    index=0
)

if stock_choice == "CUSTOM":
    custom_input = st.sidebar.text_input(
        "Enter Stock Ticker Symbol:",
        value="WIPRO.NS",
        help="Type any valid ticker. NSE stocks need a '.NS' suffix (e.g. WIPRO.NS, TATASTEEL.NS), BSE needs '.BO'. US tickers need no suffix (e.g. COIN, JPM, DIS)."
    ).strip().upper()
    selected_company = custom_input if custom_input else "RELIANCE.NS"
else:
    selected_company = stock_choice

currency = get_currency_symbol(selected_company)

# Live Feed Toggle & Controls
st.sidebar.markdown("---")
st.sidebar.subheader("Feed Configuration")
live_mode = st.sidebar.toggle("Real-Time Market Feed", value=True, help="Fetch live quotes and headlines from Yahoo Finance API")

live_news_list = []
latest_fetch_time = None
is_live_active = False

is_preloaded = selected_company in df_all["company"].unique()

if is_preloaded:
    company_hist = df_all[df_all["company"] == selected_company].sort_values("Date")
    hist_end_str = company_hist["Date"].max().strftime("%Y-%m-%d")

    if live_mode:
        try:
            new_live_rows, live_news_list, latest_fetch_time = fetch_live_market_and_news(selected_company, hist_end_str)
            if not new_live_rows.empty:
                company_df = merge_historical_and_live(df_all, new_live_rows, selected_company)
                is_live_active = True
                st.sidebar.markdown(f'<span class="live-badge"><span class="live-dot"></span> LIVE SYNCED (+{len(new_live_rows)} sessions)</span>', unsafe_allow_html=True)
            else:
                company_df = company_hist
                st.sidebar.markdown('<span class="live-badge"><span class="live-dot"></span> LIVE • UP TO DATE</span>', unsafe_allow_html=True)
        except Exception as e:
            st.sidebar.warning(f"Live fetch notice: {e}")
            company_df = company_hist
    else:
        company_df = company_hist
        st.sidebar.markdown('<span class="static-badge">STATIC ARCHIVE</span>', unsafe_allow_html=True)
else:
    # On-Demand Live Fetch for any user-selected stock in the world
    with st.spinner(f"Fetching real-time market data for {selected_company}..."):
        try:
            custom_df, live_news_list = fetch_full_ticker_data(selected_company)
        except Exception as e:
            st.sidebar.warning(f"Live fetch notice: {e}")
            custom_df, live_news_list = pd.DataFrame(), []

        if not custom_df.empty:
            company_df = custom_df.sort_values("Date")
            is_live_active = True
            st.sidebar.markdown(f'<span class="live-badge"><span class="live-dot"></span> LIVE ON-DEMAND ({len(company_df)} sessions)</span>', unsafe_allow_html=True)
        else:
            st.sidebar.error(f"Ticker '{selected_company}' not found or unavailable right now. Falling back to AAPL.")
            selected_company = "AAPL"
            company_df = df_all[df_all["company"] == "AAPL"].sort_values("Date")

if st.sidebar.button("Force Refresh Feed", use_container_width=True, help="Clear cache and fetch newest quotes"):
    fetch_live_market_and_news.clear()
    fetch_full_ticker_data.clear()
    st.rerun()

# Score live news headlines with FinBERT if live mode active
if is_live_active and live_news_list:
    try:
        tokenizer, finbert_model = load_finbert()
        scores = []
        for article in live_news_list:
            res = analyze_text_finbert(article["headline_clean"], tokenizer, finbert_model)
            article["positive"] = res["positive"]
            article["negative"] = res["negative"]
            article["neutral"] = res["neutral"]
            article["sentiment_score"] = res["sentiment_score"]
            scores.append(res["sentiment_score"])
        if scores:
            company_df.loc[company_df.index[-1], "daily_sentiment_score"] = float(np.mean(scores))
            company_df.loc[company_df.index[-1], "article_count"] = float(len(scores))
    except Exception:
        pass

# Calculate Bollinger Bands & MACD dynamically for charts
company_df["STD20"] = company_df["Close"].rolling(window=20).std().fillna(0.0)
company_df["Upper_Band"] = company_df["MA20"] + (company_df["STD20"] * 2)
company_df["Lower_Band"] = company_df["MA20"] - (company_df["STD20"] * 2)

company_df["EMA12"] = company_df["Close"].ewm(span=12, adjust=False).mean()
company_df["EMA26"] = company_df["Close"].ewm(span=26, adjust=False).mean()
company_df["MACD"] = company_df["EMA12"] - company_df["EMA26"]
company_df["MACD_Signal"] = company_df["MACD"].ewm(span=9, adjust=False).mean()
company_df["MACD_Hist"] = company_df["MACD"] - company_df["MACD_Signal"]

latest_row = company_df.iloc[-1]
latest_price = latest_row["Close"]
latest_rsi = latest_row["RSI"]
latest_vol = latest_row["volatility"]
latest_sent = latest_row["daily_sentiment_score"]
latest_date_str = latest_row["Date"].strftime("%b %d, %Y")

# Date Range Filter in Sidebar (Default: Previous 1 month from latest date)
st.sidebar.markdown("---")
min_date = company_df["Date"].min().to_pydatetime()
max_date = company_df["Date"].max().to_pydatetime()
default_start_date = max(min_date, max_date - timedelta(days=30))

date_range = st.sidebar.date_input(
    "Date Range",
    value=(default_start_date, max_date),
    min_value=min_date,
    max_value=max_date,
    key=f"date_range_{selected_company}",
    help="Filter technical charts by date range. Default: past 1 month."
)

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
    filtered_df = company_df[(company_df["Date"] >= start_date) & (company_df["Date"] <= end_date)]
else:
    filtered_df = company_df




# ==========================================
# MAIN HEADER & OVERVIEW CARDS
# ==========================================
company_display = get_company_display_name(selected_company)
header_badge = (
    f'<div class="live-badge"><span class="live-dot"></span> LIVE DATA • {latest_date_str}</div>'
    if is_live_active else
    f'<div class="static-badge">ARCHIVED DATA • {latest_date_str}</div>'
)

st.markdown(
    f"""
    <div class="app-header">
        <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 12px;">
            <div>
                <h1>{company_display} ({selected_company}) Market Intelligence</h1>
                <p>Real-Time Financial Sentiment (FinBERT), Technical Signal Engineering & SHAP Explainable XGBoost Predictions</p>
            </div>
            <div>
                {header_badge}
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown("<div style='margin-top: 1.75rem;'></div>", unsafe_allow_html=True)




# ==========================================
# LATEST MARKET SNAPSHOT
# ==========================================
st.subheader("Latest Market Snapshot")
snap1, snap2, snap3, snap4, snap5 = st.columns(5)
snap1.metric("Last Close", f"{currency}{latest_price:.2f}", f"{latest_row['daily_return']*100:+.2f}%")
snap2.metric("Session Date", latest_row["Date"].strftime("%d %b %y"))
snap3.metric("RSI (14)", f"{latest_rsi:.1f}")
snap4.metric("Volatility (20D)", f"{latest_vol:.3f}")
snap5.metric("Sentiment Score", f"{latest_sent:+.3f}")
st.markdown("<div style='margin-bottom: 1.75rem;'></div>", unsafe_allow_html=True)

# Top Metrics Row (rendered inside each tab, right under the tab bar)
X_latest = pd.DataFrame([latest_row[FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
pred = model.predict(X_latest)[0]
prob = model.predict_proba(X_latest)[0][1]

def render_top_metrics():
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        direction_badge = '<span class="badge badge-bullish">BULLISH (UP)</span>' if pred == 1 else '<span class="badge badge-bearish">BEARISH (DOWN)</span>'
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Next-Day Direction</div>
                <div class="metric-value">{direction_badge}</div>
                <div class="metric-sub" style="color:#9ca3af;">Model Target Signal</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Bullish Confidence</div>
                <div class="metric-value">{prob:.1%}</div>
                <div class="metric-sub" style="color: {'#34d399' if prob >= 0.5 else '#f87171'};">
                    {'High Upside Probability' if prob >= 0.5 else 'Downside Bias'}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:
        rsi_color = '#f87171' if latest_rsi > 70 else ('#34d399' if latest_rsi < 30 else '#00f2fe')
        rsi_status = 'Overbought' if latest_rsi > 70 else ('Oversold' if latest_rsi < 30 else 'Neutral Range')
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Technical RSI (14)</div>
                <div class="metric-value" style="color:{rsi_color};">{latest_rsi:.1f}</div>
                <div class="metric-sub" style="color:{rsi_color};">{rsi_status}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col4:
        sent_color = '#34d399' if latest_sent > 0.05 else ('#f87171' if latest_sent < -0.05 else '#9ca3af')
        sent_label = 'Positive Signal' if latest_sent > 0.05 else ('Negative Signal' if latest_sent < -0.05 else 'Neutral / Low Volume')
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">FinBERT Daily Score</div>
                <div class="metric-value" style="color:{sent_color};">{latest_sent:+.3f}</div>
                <div class="metric-sub" style="color:{sent_color};">{sent_label}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

# ==========================================
# MAIN TABS NAVIGATION
# ==========================================
tab_analytics, tab_news, tab_model, tab_simulator = st.tabs([
    "Market & Price Analytics",
    "News Intelligence & FinBERT",
    "Model & SHAP Explainability",
    "Scenario Simulator & Live NLP"
])

# ------------------------------------------
# TAB 1: MARKET & PRICE ANALYTICS
# ------------------------------------------
with tab_analytics:
    render_top_metrics()
    st.subheader(f"{selected_company} — Market Price & Technical Analytics")

    # Modular Chart Selection Options
    chart_view = st.radio(
        "Select Technical View:",
        options=[
            "Price & Daily Change (Previous Close vs Today)",
            "️ Candlestick & Moving Averages",
            "Bollinger Bands (Volatility Channel)",
            "Trading Volume Analysis",
            "MACD Momentum Oscillator",
            "️ Full Multi-Panel Studio (All Indicators)"
        ],
        index=0,  # Default: Previous Close vs Today's Price
        horizontal=True
    )

    # Compute Previous Session vs Today's Session
    today_row = filtered_df.iloc[-1]
    today_price = float(today_row["Close"])
    today_date = today_row["Date"].strftime("%b %d, %Y")

    if len(company_df) >= 2:
        prev_idx = company_df.index.get_loc(today_row.name) - 1 if today_row.name in company_df.index else -2
        prev_row = company_df.iloc[max(0, prev_idx)]
        prev_price = float(prev_row["Close"])
        prev_date = prev_row["Date"].strftime("%b %d, %Y")
    else:
        prev_row = today_row
        prev_price = today_price
        prev_date = today_date

    diff_dollar = today_price - prev_price
    diff_pct = (diff_dollar / prev_price) * 100 if prev_price > 0 else 0.0
    change_color = "#10b981" if diff_dollar >= 0 else "#ef4444"
    change_sign = "+" if diff_dollar >= 0 else ""

    # ----------------------------------------------------
    # VIEW 1 (DEFAULT): Previous Close vs Today's Current Price
    # ----------------------------------------------------
    if chart_view == "Price & Daily Change (Previous Close vs Today)":
        c_p1, c_p2, c_p3, c_p4 = st.columns(4)
        c_p1.metric("Previous Day Close", f"{currency}{prev_price:.2f}", f"Session: {prev_date}")
        c_p2.metric("Current / Today Price", f"{currency}{today_price:.2f}", f"{change_sign}{diff_dollar:.2f} ({change_sign}{diff_pct:.2f}%)")
        c_p3.metric("Today Range (High / Low)", f"{currency}{float(today_row['High']):.2f} / {currency}{float(today_row['Low']):.2f}")
        c_p4.metric("Today's Open Price", f"{currency}{float(today_row['Open']):.2f}", f"Vol: {int(today_row['Volume']):,}")

        fig_price = go.Figure()

        # Compute dynamic Y-axis bounds to tightly frame the price movement
        y_vals = [float(v) for v in filtered_df["Close"].dropna()] + [prev_price, today_price]
        if y_vals:
            min_val = min(y_vals)
            max_val = max(y_vals)
            padding = (max_val - min_val) * 0.15 if max_val > min_val else min_val * 0.05
            y_min = max(0.0, min_val - padding)
            y_max = max_val + padding
        else:
            y_min, y_max = None, None

        # Clean Line Chart with subtle markers for each session
        fig_price.add_trace(go.Scatter(
            x=filtered_df["Date"],
            y=filtered_df["Close"],
            mode="lines+markers",
            name="Daily Close",
            line=dict(color="#00f2fe", width=2.5),
            marker=dict(size=5, color="#00f2fe", line=dict(width=1, color="#ffffff")),
            hovertemplate="<b>Date</b>: %{x|%b %d, %Y}<br><b>Close</b>: " + currency + "%{y:.2f}<extra></extra>"
        ))

        # Horizontal Marker for Previous Close
        fig_price.add_hline(
            y=prev_price,
            line_dash="dash",
            line_color="#f59e0b",
            line_width=1.5,
            annotation_text=f"Prev Close: {currency}{prev_price:.2f} ({prev_date})",
            annotation_position="top left",
            annotation_font_color="#f59e0b",
            annotation_font_size=11
        )

        # Horizontal Marker for Today's Price
        fig_price.add_hline(
            y=today_price,
            line_dash="dot",
            line_color=change_color,
            line_width=2,
            annotation_text=f"Current: {currency}{today_price:.2f} ({change_sign}{diff_pct:.2f}%)",
            annotation_position="bottom right",
            annotation_font_color=change_color,
            annotation_font_size=12
        )

        fig_price.update_layout(
            title=f"{selected_company} — Price Movement (Prev Close: {currency}{prev_price:.2f} ➔ Today: {currency}{today_price:.2f})",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(19, 24, 34, 0.5)",
            height=500,
            margin=dict(l=20, r=20, t=50, b=20),
            xaxis_title="Date",
            yaxis=dict(
                title=f"Price ({'INR' if currency == '₹' else 'USD'})",
                range=[y_min, y_max] if y_min is not None else None,
                tickprefix=currency,
                gridcolor="rgba(255, 255, 255, 0.06)"
            ),
            xaxis=dict(
                gridcolor="rgba(255, 255, 255, 0.06)"
            ),
            hovermode="x unified"
        )
        st.plotly_chart(fig_price, width="stretch", config={'displayModeBar': 'hover'})

    # ----------------------------------------------------
    # VIEW 2: Candlestick & Moving Averages
    # ----------------------------------------------------
    elif chart_view == "️ Candlestick & Moving Averages":
        c_opt1, c_opt2 = st.columns([1, 1])
        with c_opt1:
            show_ma5 = st.checkbox("Show 5-Day Moving Average (MA5)", value=True)
        with c_opt2:
            show_ma20 = st.checkbox("Show 20-Day Moving Average (MA20)", value=True)

        fig_candle = go.Figure()
        fig_candle.add_trace(go.Candlestick(
            x=filtered_df["Date"],
            open=filtered_df["Open"],
            high=filtered_df["High"],
            low=filtered_df["Low"],
            close=filtered_df["Close"],
            name="Price",
            increasing_line_color="#10b981",
            decreasing_line_color="#ef4444"
        ))
        if show_ma5:
            fig_candle.add_trace(go.Scatter(x=filtered_df["Date"], y=filtered_df["MA5"], name="MA5", line=dict(color="#f59e0b", width=1.5)))
        if show_ma20:
            fig_candle.add_trace(go.Scatter(x=filtered_df["Date"], y=filtered_df["MA20"], name="MA20", line=dict(color="#00f2fe", width=1.5)))

        fig_candle.update_layout(
            title=f"{selected_company} Candlestick & Moving Averages",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(19, 24, 34, 0.5)",
            height=500,
            margin=dict(l=20, r=20, t=50, b=20),
            xaxis_rangeslider_visible=False,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_candle, width="stretch", config={'displayModeBar': 'hover'})

    # ----------------------------------------------------
    # VIEW 3: Bollinger Bands
    # ----------------------------------------------------
    elif chart_view == "Bollinger Bands (Volatility Channel)":
        fig_bb = go.Figure()
        fig_bb.add_trace(go.Scatter(x=filtered_df["Date"], y=filtered_df["Close"], name="Close Price", line=dict(color="#ffffff", width=2)))
        fig_bb.add_trace(go.Scatter(x=filtered_df["Date"], y=filtered_df["Upper_Band"], name="Upper Band", line=dict(color="rgba(168, 85, 247, 0.7)", width=1.2, dash="dot")))
        fig_bb.add_trace(go.Scatter(x=filtered_df["Date"], y=filtered_df["Lower_Band"], name="Lower Band", line=dict(color="rgba(168, 85, 247, 0.7)", width=1.2, dash="dot"), fill='tonexty', fillcolor='rgba(168, 85, 247, 0.08)'))
        fig_bb.add_trace(go.Scatter(x=filtered_df["Date"], y=filtered_df["MA20"], name="Middle (MA20)", line=dict(color="#00f2fe", width=1.2, dash="dash")))

        fig_bb.update_layout(
            title=f"{selected_company} Bollinger Bands (20D, ±2σ Envelope)",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(19, 24, 34, 0.5)",
            height=500,
            margin=dict(l=20, r=20, t=50, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_bb, width="stretch", config={'displayModeBar': 'hover'})

    # ----------------------------------------------------
    # VIEW 4: Trading Volume Analysis
    # ----------------------------------------------------
    elif chart_view == "Trading Volume Analysis":
        colors_vol = ["#10b981" if c >= o else "#ef4444" for c, o in zip(filtered_df["Close"], filtered_df["Open"])]
        vol_ma = filtered_df["Volume"].rolling(20, min_periods=1).mean()

        fig_vol = go.Figure()
        fig_vol.add_trace(go.Bar(x=filtered_df["Date"], y=filtered_df["Volume"], name="Volume", marker_color=colors_vol, opacity=0.85))
        fig_vol.add_trace(go.Scatter(x=filtered_df["Date"], y=vol_ma, name="20D Avg Volume", line=dict(color="#f59e0b", width=1.8)))

        fig_vol.update_layout(
            title=f"{selected_company} Daily Trading Volume",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(19, 24, 34, 0.5)",
            height=480,
            margin=dict(l=20, r=20, t=50, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_vol, width="stretch", config={'displayModeBar': 'hover'})

    # ----------------------------------------------------
    # VIEW 5: MACD Momentum Oscillator
    # ----------------------------------------------------
    elif chart_view == "MACD Momentum Oscillator":
        fig_macd = go.Figure()
        fig_macd.add_trace(go.Scatter(x=filtered_df["Date"], y=filtered_df["MACD"], name="MACD (12, 26)", line=dict(color="#00f2fe", width=1.8)))
        fig_macd.add_trace(go.Scatter(x=filtered_df["Date"], y=filtered_df["MACD_Signal"], name="Signal (9)", line=dict(color="#f43f5e", width=1.8)))
        colors_macd = ["#10b981" if val >= 0 else "#ef4444" for val in filtered_df["MACD_Hist"]]
        fig_macd.add_trace(go.Bar(x=filtered_df["Date"], y=filtered_df["MACD_Hist"], name="Histogram", marker_color=colors_macd, opacity=0.7))

        fig_macd.update_layout(
            title=f"{selected_company} Moving Average Convergence Divergence (MACD)",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(19, 24, 34, 0.5)",
            height=480,
            margin=dict(l=20, r=20, t=50, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_macd, width="stretch", config={'displayModeBar': 'hover'})

    # ----------------------------------------------------
    # VIEW 6: Combined Multi-Panel Studio
    # ----------------------------------------------------
    else:
        fig_full = make_subplots(
            rows=3, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.04,
            subplot_titles=(f"{selected_company} Candlestick & Overlays", "Trading Volume", "MACD Indicator"),
            row_heights=[0.55, 0.20, 0.25]
        )
        fig_full.add_trace(go.Candlestick(x=filtered_df["Date"], open=filtered_df["Open"], high=filtered_df["High"], low=filtered_df["Low"], close=filtered_df["Close"], name="Price", increasing_line_color="#10b981", decreasing_line_color="#ef4444"), row=1, col=1)
        fig_full.add_trace(go.Scatter(x=filtered_df["Date"], y=filtered_df["MA5"], name="MA5", line=dict(color="#f59e0b", width=1.2)), row=1, col=1)
        fig_full.add_trace(go.Scatter(x=filtered_df["Date"], y=filtered_df["MA20"], name="MA20", line=dict(color="#00f2fe", width=1.2)), row=1, col=1)
        fig_full.add_trace(go.Scatter(x=filtered_df["Date"], y=filtered_df["Upper_Band"], name="Upper BB", line=dict(color="rgba(168, 85, 247, 0.5)", width=1, dash="dot")), row=1, col=1)
        fig_full.add_trace(go.Scatter(x=filtered_df["Date"], y=filtered_df["Lower_Band"], name="Lower BB", line=dict(color="rgba(168, 85, 247, 0.5)", width=1, dash="dot")), row=1, col=1)

        colors_vol = ["#10b981" if c >= o else "#ef4444" for c, o in zip(filtered_df["Close"], filtered_df["Open"])]
        fig_full.add_trace(go.Bar(x=filtered_df["Date"], y=filtered_df["Volume"], name="Volume", marker_color=colors_vol, opacity=0.8), row=2, col=1)

        fig_full.add_trace(go.Scatter(x=filtered_df["Date"], y=filtered_df["MACD"], name="MACD", line=dict(color="#00f2fe", width=1.2)), row=3, col=1)
        fig_full.add_trace(go.Scatter(x=filtered_df["Date"], y=filtered_df["MACD_Signal"], name="Signal", line=dict(color="#f43f5e", width=1.2)), row=3, col=1)
        colors_macd = ["#10b981" if val >= 0 else "#ef4444" for val in filtered_df["MACD_Hist"]]
        fig_full.add_trace(go.Bar(x=filtered_df["Date"], y=filtered_df["MACD_Hist"], name="Hist", marker_color=colors_macd, opacity=0.6), row=3, col=1)

        fig_full.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(19, 24, 34, 0.5)",
            height=700,
            margin=dict(l=20, r=20, t=40, b=20),
            xaxis_rangeslider_visible=False,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_full, width="stretch", config={'displayModeBar': 'hover'})

# ------------------------------------------
# TAB 2: NEWS INTELLIGENCE & FINBERT
# ------------------------------------------
with tab_news:
    render_top_metrics()
    st.subheader(f"{selected_company} — FinBERT Financial News Intelligence")

    company_name = POPULAR_STOCKS.get(selected_company, selected_company)
    matched_hist = df_news_all[
        (df_news_all["company"] == selected_company) | 
        (df_news_all["company"] == company_name)
    ].copy() if not df_news_all.empty else pd.DataFrame()

    if live_news_list:
        live_news_df = pd.DataFrame(live_news_list)
        for col in ["positive", "negative", "neutral", "sentiment_score"]:
            if col not in live_news_df.columns:
                live_news_df[col] = 0.0
        company_news = pd.concat([live_news_df, matched_hist], ignore_index=True)
    else:
        company_news = matched_hist

    if not company_news.empty:
        col_f1, col_f2 = st.columns([2, 1])
        with col_f1:
            sentiment_filter = st.radio(
                "Filter News by Sentiment:",
                ["All", "Positive", "Neutral", "Negative"],
                horizontal=True
            )
        
        if sentiment_filter != "All":
            if sentiment_filter == "Positive":
                filtered_news = company_news[company_news["sentiment_score"] > 0.05]
            elif sentiment_filter == "Negative":
                filtered_news = company_news[company_news["sentiment_score"] < -0.05]
            else:
                filtered_news = company_news[(company_news["sentiment_score"] >= -0.05) & (company_news["sentiment_score"] <= 0.05)]
        else:
            filtered_news = company_news

        # Metrics Breakdown
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Tracked Articles", len(company_news))
        avg_score = company_news["sentiment_score"].mean()
        m2.metric("Average FinBERT Score", f"{avg_score:+.3f}")
        pos_count = len(company_news[company_news["sentiment_score"] > 0.05])
        neg_count = len(company_news[company_news["sentiment_score"] < -0.05])
        m3.metric("Positive Articles", pos_count)
        m4.metric("Negative Articles", neg_count)

        st.markdown("---")

        for idx, row in filtered_news.iterrows():
            pos_p = row.get("positive", 0.0)
            neg_p = row.get("negative", 0.0)
            neu_p = row.get("neutral", 0.0)
            score = row.get("sentiment_score", 0.0)
            is_live_article = row.get("is_live", False)

            if score > 0.05:
                badge_html = f'<span class="badge badge-bullish">POSITIVE ({pos_p:.1%})</span>'
            elif score < -0.05:
                badge_html = f'<span class="badge badge-bearish">NEGATIVE ({neg_p:.1%})</span>'
            else:
                badge_html = f'<span class="badge badge-neutral">NEUTRAL ({neu_p:.1%})</span>'

            live_badge_html = (
                '<span style="background: rgba(0, 242, 254, 0.15); color: #00f2fe; border: 1px solid rgba(0, 242, 254, 0.4); padding: 2px 8px; border-radius: 9999px; font-size: 0.72rem; font-weight: 700; margin-left: 8px;">LIVE WIRE</span>'
                if is_live_article else ''
            )

            date_str = pd.to_datetime(row["date"]).strftime("%b %d, %Y")
            source_str = row.get("source", "Financial News")
            title = row.get("headline_clean", "News Title")
            desc = row.get("description_clean", "")
            if pd.isna(desc) or not str(desc).strip():
                desc = "Live market announcement / financial news report."

            st.markdown(
                f"""
                <div class="news-card">
                    <div class="news-header">
                        <div>
                            <span class="news-source">{source_str}</span>
                            {live_badge_html}
                        </div>
                        <span class="news-date">{date_str}</span>
                    </div>
                    <div class="news-title">{title}</div>
                    <div class="news-desc">{desc}</div>
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-top: 10px;">
                        <div>{badge_html}</div>
                        <div style="font-size: 0.85rem; color: #9ca3af;">
                            Pos: <strong style="color:#34d399">{pos_p:.1%}</strong> | 
                            Neu: <strong style="color:#d1d5db">{neu_p:.1%}</strong> | 
                            Neg: <strong style="color:#f87171">{neg_p:.1%}</strong>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
    else:
        st.info("No news headlines found for this company.")

# ------------------------------------------
# TAB 3: MODEL & SHAP EXPLAINABILITY
# ------------------------------------------
with tab_model:
    render_top_metrics()
    st.subheader("Model Prediction & SHAP Feature Attribution")
    
    col_g1, col_g2 = st.columns([1, 1.2])

    with col_g1:
        st.markdown("### Model Probability Gauge")
        
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=prob * 100,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': f"{selected_company} Next-Day Bullish Probability (%)", 'font': {'size': 16, 'color': '#ffffff'}},
            gauge={
                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#ffffff"},
                'bar': {'color': "#00f2fe"},
                'bgcolor': "rgba(19, 24, 34, 0.8)",
                'borderwidth': 1,
                'bordercolor': "rgba(255, 255, 255, 0.1)",
                'steps': [
                    {'range': [0, 45], 'color': 'rgba(239, 68, 68, 0.3)'},
                    {'range': [45, 55], 'color': 'rgba(156, 163, 175, 0.3)'},
                    {'range': [55, 100], 'color': 'rgba(16, 185, 129, 0.3)'}
                ],
                'threshold': {
                    'line': {'color': "#ffffff", 'width': 4},
                    'thickness': 0.75,
                    'value': 50
                }
            }
        ))

        fig_gauge.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            height=320,
            margin=dict(l=20, r=20, t=50, b=20)
        )
        st.plotly_chart(fig_gauge, width='stretch', config={'displayModeBar': 'hover'})

        st.caption(
            "ℹ️ **Model Note**: Trained on chronological train/test splits. "
            "Next-day stock direction is highly competitive; SHAP reveals exact feature contributions driving this output."
        )

    with col_g2:
        st.markdown("### SHAP Feature Impact Waterfall")
        
        shap_vals = explainer.shap_values(X_latest)[0]
        
        shap_df = pd.DataFrame({
            "Feature": FEATURE_COLUMNS,
            "SHAP Value": shap_vals,
            "Feature Value": X_latest.values[0]
        }).sort_values("SHAP Value", key=abs, ascending=True)

        colors_shap = ["#10b981" if v > 0 else "#ef4444" for v in shap_df["SHAP Value"]]

        fig_shap = go.Figure(go.Bar(
            x=shap_df["SHAP Value"],
            y=shap_df["Feature"],
            orientation='h',
            marker=dict(color=colors_shap),
            text=[f"{v:+.4f}" for v in shap_df["SHAP Value"]],
            textposition="outside"
        ))

        fig_shap.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(19, 24, 34, 0.5)",
            xaxis_title="SHAP Value (Pushes prediction UP if Positive, DOWN if Negative)",
            height=340,
            margin=dict(l=20, r=20, t=20, b=20)
        )
        st.plotly_chart(fig_shap, width='stretch', config={'displayModeBar': 'hover'})

    st.markdown("---")
    st.subheader("Latest Input Feature Ranking & Values")
    st.dataframe(shap_df.sort_values("SHAP Value", key=abs, ascending=False), width='stretch')

# ------------------------------------------
# TAB 4: SCENARIO SIMULATOR & LIVE NLP
# ------------------------------------------
with tab_simulator:
    render_top_metrics()
    st.subheader("Interactive Scenario Simulator & Live FinBERT NLP")

    col_sim1, col_sim2 = st.columns([1, 1])

    with col_sim1:
        st.markdown("### 1. Live FinBERT Sentiment Tester")
        st.write("Enter a custom market headline or earnings announcement to score its sentiment in real-time using ProsusAI/finbert.")

        default_headline = f"{selected_company} announces quarterly revenue exceeding analyst expectations with record AI demand."
        headline_input = st.text_area("Custom Market Headline", value=default_headline, height=100)

        if st.button("Analyze Headline Sentiment", type="primary"):
            with st.spinner("Running FinBERT transformer model..."):
                tokenizer, finbert_model = load_finbert()
                res = analyze_text_finbert(headline_input, tokenizer, finbert_model)

            st.markdown("#### FinBERT Sentiment Scores:")
            p_pos, p_neg, p_neu = res["positive"], res["negative"], res["neutral"]
            sent_score = res["sentiment_score"]

            st.write(f"**Positive:** {p_pos:.1%}")
            st.progress(min(max(p_pos, 0.0), 1.0))

            st.write(f"**Neutral:** {p_neu:.1%}")
            st.progress(min(max(p_neu, 0.0), 1.0))

            st.write(f"**Negative:** {p_neg:.1%}")
            st.progress(min(max(p_neg, 0.0), 1.0))

            st.metric("Derived Sentiment Score (Pos - Neg)", f"{sent_score:+.3f}")
            st.session_state["sim_sentiment"] = sent_score
            st.success("Analysis complete! Score ready for scenario testing.")

    with col_sim2:
        st.markdown("### ️ 2. What-If Scenario Predictor")
        st.write("Adjust indicators to see how model predictions & SHAP attributions change dynamically.")

        sim_sent = st.session_state.get("sim_sentiment", float(latest_row["daily_sentiment_score"]))

        input_rsi = st.slider("RSI (14)", 10.0, 90.0, float(latest_row["RSI"]))
        input_vol = st.slider("Volatility (20D)", 0.005, 0.08, float(latest_row["volatility"]), step=0.001)
        input_sent = st.slider("Daily Sentiment Score", -1.0, 1.0, float(sim_sent), step=0.05)
        input_return = st.slider("Daily Return (%)", -5.0, 5.0, float(latest_row["daily_return"] * 100), step=0.1) / 100.0

        # Construct What-If feature vector
        what_if_dict = {
            "Close": float(latest_row["Close"]),
            "Volume": float(latest_row["Volume"]),
            "MA5": float(latest_row["MA5"]),
            "MA20": float(latest_row["MA20"]),
            "RSI": input_rsi,
            "daily_return": input_return,
            "volatility": input_vol,
            "daily_sentiment_score": input_sent,
            "article_count": float(latest_row["article_count"]) if latest_row["article_count"] > 0 else 1.0
        }

        X_sim = pd.DataFrame([what_if_dict], columns=FEATURE_COLUMNS)
        sim_pred = model.predict(X_sim)[0]
        sim_prob = model.predict_proba(X_sim)[0][1]

        st.markdown("#### Scenario Output:")
        c1, c2 = st.columns(2)
        with c1:
            st.metric("Predicted Direction", "UP" if sim_pred == 1 else "DOWN")
        with c2:
            st.metric("Bullish Probability", f"{sim_prob:.1%}")

        # Live SHAP for simulation
        sim_shap = explainer.shap_values(X_sim)[0]
        sim_shap_df = pd.DataFrame({
            "Feature": FEATURE_COLUMNS,
            "SHAP Value": sim_shap
        }).sort_values("SHAP Value", key=abs, ascending=True)

        fig_sim_shap = go.Figure(go.Bar(
            x=sim_shap_df["SHAP Value"],
            y=sim_shap_df["Feature"],
            orientation='h',
            marker_color=["#10b981" if v > 0 else "#ef4444" for v in sim_shap_df["SHAP Value"]]
        ))
        fig_sim_shap.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            title="Simulated SHAP Contributions",
            height=280,
            margin=dict(l=10, r=10, t=40, b=10)
        )
        st.plotly_chart(fig_sim_shap, width='stretch', config={'displayModeBar': 'hover'})

# Footer
st.markdown(
    """
    ---
    <div style="text-align: center; color: #9ca3af; font-size: 0.85rem; padding: 10px;">
        <strong>AI-Powered Stock Market Intelligence Platform</strong> • Powered by Streamlit, FinBERT, XGBoost & SHAP<br>
        Built by Yogesh Kumar
    </div>
    """,
    unsafe_allow_html=True
)