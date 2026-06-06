import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from ta.momentum import RSIIndicator
from ta.trend import MACD
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix
import os

print("🚀 Starting Hour 5: Feature Engineering & XGBoost Training...")

# 1. Load the FinBERT-scored dataset
data_path = 'data/sentiment_scores.csv'
if not os.path.exists(data_path):
    print(f"❌ Error: {data_path} not found! Ensure your downloaded file is named correctly.")
    exit()

df = pd.read_csv(data_path)

# Ensure data is chronological for rolling metrics
df = df.sort_values(by=['Ticker', 'Date']).reset_index(drop=True)

print("📈 Calculating Advanced Technical Spices (ta library + Rolling Sentiment)...")

# 2. Extract Technical Indicators using 'ta' library (3 lines each)
# Calculate 14-day RSI
rsi_inst = RSIIndicator(close=df['Close'], window=14)
df['RSI'] = rsi_inst.rsi().fillna(50)

# Calculate MACD
macd_inst = MACD(close=df['Close'])
df['MACD'] = macd_inst.macd().fillna(0)
df['MACD_Signal'] = macd_inst.macd_signal().fillna(0)

# 3. Rolling Sentiment (3-day rolling average of our FinBERT Sentiment Values)
df['Rolling_Sentiment_3d'] = df.groupby('Ticker')['Sentiment_Value'].transform(lambda x: x.rolling(window=3, min_periods=1).mean())

# 4. Create the Tomorrow Target Column (.shift(-1))
# Target is 1 if tomorrow's Close is higher than today's Close, otherwise 0
df['Target'] = (df.groupby('Ticker')['Close'].shift(-1) > df['Close']).astype(int)

# Clean up any NaN elements caused by indicators or shifts
df.dropna(subset=['RSI', 'MACD', 'Target'], inplace=True)

# 5. Feature Selection and Split
features = ['Close', 'Volume', 'RSI', 'MACD', 'MACD_Signal', 'Rolling_Sentiment_3d']
X = df[features]
y = df['Target']

# Splitting data (using shuffle=False to respect time-series structure)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)

# 6. Train XGBoost Classifier (10 lines of code)
print("🏋️‍♂️ Training XGBoost Classifier...")
model = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42)
model.fit(X_train, y_train)

# 7. Generate Metrics & Print Classification Report
y_pred = model.predict(X_test)
print("\n📊 Model Classification Report:")
print(classification_report(y_test, y_pred))

# 8. Bake the Evaluation Plots (Saving to data/ folder for your Word Report)
print("🎨 Generating and saving evaluation graphics...")

# Plot A: Confusion Matrix
plt.figure(figsize=(5, 4))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Down', 'Up'], yticklabels=['Down', 'Up'])
plt.title('Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('data/confusion_matrix.png')
plt.close()

# Plot B: Feature Importance Chart
plt.figure(figsize=(6, 4))
importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=True)
importances.plot(kind='barh', color='teal')
plt.title('Feature Importance')
plt.tight_layout()
plt.savefig('data/feature_importance.png')
plt.close()

print("✅ Hour 5 complete! plots saved to 'data/confusion_matrix.png' and 'data/feature_importance.png'")