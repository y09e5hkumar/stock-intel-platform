import streamlit as st
import pandas as pd
import joblib
import shap
import plotly.graph_objects as go

FEATURE_COLUMNS = [
    "Close", "Volume", "MA5", "MA20", "RSI",
    "daily_return", "volatility", "daily_sentiment_score", "article_count",
]

st.set_page_config(page_title="Stock Intelligence Platform", layout="wide")


@st.cache_data
def load_data():
    df = pd.read_csv("data/processed/final_features.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date")


@st.cache_resource
def load_model():
    return joblib.load("data/model/xgb_model.pkl")


df = load_data()
model = load_model()

st.title("📈 AI-Powered Stock Market Intelligence Platform")

# --- Sidebar: company selector ---
companies = df["company"].unique()
selected_company = st.sidebar.selectbox("Select Company", companies)

company_df = df[df["company"] == selected_company].sort_values("Date")

# --- Price chart ---
st.subheader(f"{selected_company} — Price History")
fig = go.Figure()
fig.add_trace(go.Scatter(x=company_df["Date"], y=company_df["Close"], name="Close Price"))
fig.add_trace(go.Scatter(x=company_df["Date"], y=company_df["MA5"], name="MA5", line=dict(dash="dot")))
fig.add_trace(go.Scatter(x=company_df["Date"], y=company_df["MA20"], name="MA20", line=dict(dash="dot")))
st.plotly_chart(fig, use_container_width=True)

# --- Sentiment trend ---
st.subheader(f"{selected_company} — Daily Sentiment Score")
sentiment_nonzero = company_df[company_df["daily_sentiment_score"] != 0]
if len(sentiment_nonzero) > 0:
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(x=sentiment_nonzero["Date"], y=sentiment_nonzero["daily_sentiment_score"]))
    st.plotly_chart(fig2, use_container_width=True)
else:
    st.info("No sentiment data available for this company in the current range.")

# --- Latest prediction ---
st.subheader("Latest Prediction")
latest_row = company_df.iloc[[-1]]
X_latest = latest_row[FEATURE_COLUMNS]

prediction = model.predict(X_latest)[0]
probability = model.predict_proba(X_latest)[0][1]

col1, col2 = st.columns(2)
col1.metric("Predicted Direction", "📈 UP" if prediction == 1 else "📉 DOWN")
col2.metric("Confidence", f"{probability:.1%}")

st.caption(
    "Note: this model's accuracy is currently close to a naive baseline — "
    "see the SHAP explanation below for why, and the README for details on "
    "current limitations (sentiment data coverage)."
)

# --- SHAP explanation ---
st.subheader("Why this prediction? (SHAP)")

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_latest)

contributions = pd.DataFrame({
    "feature": FEATURE_COLUMNS,
    "shap_contribution": shap_values[0],
}).sort_values("shap_contribution", key=abs, ascending=False)

fig3 = go.Figure(go.Bar(
    x=contributions["shap_contribution"],
    y=contributions["feature"],
    orientation="h",
    marker_color=["crimson" if v < 0 else "seagreen" for v in contributions["shap_contribution"]],
))
fig3.update_layout(xaxis_title="SHAP contribution (positive = pushes toward UP)")
st.plotly_chart(fig3, use_container_width=True)


st.markdown(
    """
    ---
    <div style="text-align: center;">
    
    **AI-Powered Stock Market Intelligence Platform**
    
    Built with **Streamlit • XGBoost • FinBERT • SHAP • Plotly**
    
    Designed and developed by Yogesh Kumar
    
    </div>
    """,
    unsafe_allow_html=True,
)