# Real-Time Stock Sentiment vs. Price Movement Tracker

This repository contains an end-to-end financial data science pipeline that tracks and predicts stock price direction (Up/Down) by combining advanced technical indicators with deep-learning NLP sentiment extracted from financial headlines.

## Project Architecture

- **`data/`**: Holds raw data, FinBERT-scored vectors, evaluation plots (`confusion_matrix.png`, `feature_importance.png`), and processed features.
- **`src/`**: Modularized execution scripts for downloading data, preprocessing, and model training.
- **`dashboard/`**: Streamlit interactive application script (`app.py`).

## Installation

Use the package manager [pip](https://pip.pypa.io/en/stable/) to install the project dependencies inside your virtual environment.

```bash
pip install -r requirements.txt

```

## Usage

### 1. Fetch Stock Data

Downloads 1 year of historical daily OHLCV data for your designated Nifty 50 trackers (`RELIANCE.NS`, `TCS.NS`, `INFY.NS`) via Yahoo Finance.

```bash
python src/fetch_data.py

```

### 2. Preprocess and Aggregate

Cleans and aligns stock prices with financial news headlines chronologically.

```bash
python src/preprocess.py

```

### 3. Deep-Learning Sentiment Inference (Google Colab GPU)

Run your preprocessing output through the Hugging Face `prosusai/finbert` transformer pipeline to compute granular sentiment signals, then save the output back locally as `data/sentiment_scores.csv`.

### 4. Train XGBoost Classifier

Generates 14-day RSI, MACD, and 3-day Rolling Sentiment metrics, maps tomorrow's direction target variable, trains an XGBoost classifier model, and saves performance graphics.

```bash
python src/train_model.py

```

### 5. Launch the Live Dashboard

Launches a local interactive multi-page visualization engine showcasing dual-axis price vs. sentiment charts and model evaluation heatmaps.

```bash
streamlit run dashboard/app.py

```

## Dashboard Preview

* **Top KPI Metrics**: Displays Model Target Accuracy, F1-Scores, and top weights instantly.
* **Dual-Axis Charting**: Interactive time-series exploration mapping Stock Close Price (INR) against FinBERT Sentiment Values (-1 to 1).
* **Backend Analytics**: Embedded rendering of your saved Confusion Matrix and Feature Importance plots.

## Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you would like to change.

Please make sure to update tests as appropriate.


```

```