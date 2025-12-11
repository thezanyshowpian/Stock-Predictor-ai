#type: ignore
import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score

def RSI(df):
    change = df['Close'].diff()
    gain = change.clip(lower=0)
    loss = change.clip(upper=0).abs()
    avg_gain = gain.ewm(alpha=1/14,min_periods = 14).mean()
    avg_loss = loss.ewm(alpha=1/14,min_periods = 14).mean()
    rs = avg_gain/avg_loss
    return 100*(rs/(1+rs))
    
try:
    ticker = input()
except:
    ticker = 'SPY'

print("Downloading Data....")
data = yf.download(ticker,period='5y')
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

df = data[['Close','Open']].copy()

# Getting the Predictors
df['Daily_Return'] = df['Close'].pct_change()
df['SMA_50'] = df['Close'].rolling(window=50).mean()
df['Trend_Ratios'] = df['Close'] / df['SMA_50']
df['RSI'] = RSI(df)
df['Intraday_Vol'] = (df['Close']-df['Open'])/df['Open']

#Defining Tomorrow's data and target
df['Tomorrow'] = df['Close'].shift(-1)
df['Target'] = (df['Tomorrow']>df['Close']).astype(int)

df = df.dropna()

# Testing on the last 500 items and training on the remaining ones
train = df.iloc[:-500]
test = df.iloc[-500:]

# Defining Predictors
predictor = ['Daily_Return','SMA_50','Trend_Ratios','RSI','Intraday_Vol']

#The AI model
model = RandomForestClassifier(n_estimators=100, min_samples_split=10, random_state=1)

print("Training the model...")
model.fit(train[predictor], train['Target'])

preds = model.predict(test[predictor])

precision = precision_score(test['Target'], preds)

print(f"Model Precision: {precision:.2%}")

latest_data = df[predictor].tail(1)

print("\n--- Today's Market Data ---")
print(latest_data)

# Asking the Model to Predict
prediction = model.predict(latest_data)

# Asking for probablity
probability = model.predict_proba(latest_data)

# Extracting the probability of it going UP (Index 1)
confidence = probability[0][1] * 100

print("\n--- AI Recommendation for Tomorrow ---")
if prediction[0] == 1 and confidence > 60:
    print("Strong Buy Signal! (High Confidence)")
elif prediction[0] == 1:
    print("Weak Buy Signal (Risky - Low Confidence)")
else:
    print("Do Not Buy.")

print(f"Model Confidence: {confidence:.2f}%")
