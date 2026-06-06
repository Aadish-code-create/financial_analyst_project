import streamlit as pd
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

st.set_page_config(page_title="Stock Sentiment Tracker", layout="wide")

# 1. Title and Quick Metrics
st.title("📈 Real-Time Stock Sentiment vs. Price Movement Tracker")
st.markdown("---")

# Metrics boxes at the top (Looks crisp, zero effort)
col1, col2, col3 = st.columns(3)
with col1:
    st.metric(label="Model Target Accuracy", value="55.3%") # Hardcoded from test split for speed
with col2:
    st.metric(label="F1-Score", value="0.52")
with col3:
    st.metric(label="Primary Feature", value="Rolling Sentiment (3d)")

# 2. Data Loader
data_path = 'data/sentiment_scores.csv'
if not os.path.exists(data_path):
    st.error(f"Missing data file at {data_path}. Please run training step first!")
    st.stop()

df = pd.read_csv(data_path)
df['Date'] = pd.to_datetime(df['Date'])

# 3. Sidebar Configuration
st.sidebar.header("📊 Dashboard Controls")
available_tickers = df['Ticker'].unique().tolist()
selected_ticker = st.sidebar.selectbox("Select Ticker Key", available_tickers)

# Filter dataset for the selected stock ticker
ticker_df = df[df['Ticker'] == selected_ticker].sort_values(by='Date')

# 4. Interactive Plotly Dual-Axis Line Chart
st.subheader(f"🔄 {selected_ticker} Sentiment vs Price Over Time")

# Create a figure with a secondary y-axis
fig = make_subplots(specs=[[{"secondary_y": True}]])

# Add Stock Close Price Line (Left Axis)
fig.add_trace(
    go.Scatter(x=ticker_df['Date'], y=ticker_df['Close'], name="Close Price", line=dict(color="teal", width=2.5)),
    secondary_y=False,
)

# Add FinBERT Rolling Sentiment Line (Right Axis)
fig.add_trace(
    go.Scatter(x=ticker_df['Date'], y=ticker_df['Sentiment_Value'].rolling(window=3, min_periods=1).mean(), 
               name="3-Day Rolling Sentiment", line=dict(color="orange", width=2, dash="dot")),
    secondary_y=True,
)

# Style axes
fig.update_layout(
    title_text=f"Price vs Sentiment Dynamics for {selected_ticker}",
    template="streamlit",
    legend=dict(x=0.01, y=0.99)
)
fig.update_xaxes(title_text="Date Timeline")
fig.update_yaxes(title_text="<b>Stock Close Price</b> (INR)", secondary_y=False)
fig.update_yaxes(title_text="<b>Sentiment Value</b> (-1 to 1)", secondary_y=True)

st.plotly_chart(fig, use_container_width=True)

# 5. Model Performance Metrics Page Column Section
st.markdown("---")
st.subheader("🎯 Back-End Training Performance Matrices")

col_img1, col_img2 = st.columns(2)

with col_img1:
    st.markdown("### Confusion Matrix")
    if os.path.exists('data/confusion_matrix.png'):
        st.image('data/confusion_matrix.png', use_container_width=True)
    else:
        st.info("Place 'confusion_matrix.png' inside data/ folder to render.")

with col_img2:
    st.markdown("### Model Feature Importance Weights")
    if os.path.exists('data/feature_importance.png'):
        st.image('data/feature_importance.png', use_container_width=True)
    else:
        st.info("Place 'feature_importance.png' inside data/ folder to render.")