import yfinance as yf
import pandas as pd
import os

# Ensure the data directory exists
os.makedirs('data', exist_ok=True)

tickers = ["RELIANCE.NS", "TCS.NS", "INFY.NS"]

print("⚡ Fetching 1 year of daily stock data...")
# Download 1 year of daily data
raw_data = yf.download(tickers, period="1y", interval="1d")

# Clean, modern way to flatten the MultiIndex columns from yfinance
stock_df = raw_data.stack(level=1).reset_index()

# Dynamically clean column names to avoid any length mismatch
stock_df.columns = [str(col).strip() for col in stock_df.columns]

# Save it directly into your data folder
stock_df.to_csv('data/stock_prices.csv', index=False)
print("✅ Stock data successfully saved to data/stock_prices.csv!")
print("\nPreview of your data:")
print(stock_df.head(3))