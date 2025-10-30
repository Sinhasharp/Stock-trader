import yfinance as yf
import pandas as pd
import pandas_ta as ta
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
from imblearn.over_sampling import SMOTE

# (Data preparation and SMOTE code is exactly the same)
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
ticker_symbol = 'RELIANCE.NS'
print("Fetching 5-minute intraday data...")
stock_data = yf.download(ticker_symbol, period="60d", interval="5m")
if isinstance(stock_data.columns, pd.MultiIndex):
    stock_data.columns = stock_data.columns.get_level_values(0)
stock_data.columns = [col.capitalize() for col in stock_data.columns]
print("Calculating technical indicators...")
stock_data.ta.sma(length=50, append=True); stock_data.ta.rsi(length=14, append=True)
stock_data.ta.macd(append=True); stock_data.ta.atr(append=True)
stock_data.ta.bbands(append=True); stock_data.ta.obv(append=True)
stock_data.ta.stoch(append=True)
future_periods = 10; target_percent = 0.005
stock_data['Future_Close'] = stock_data['Close'].shift(-future_periods)
stock_data['Future_Return'] = (stock_data['Future_Close'] - stock_data['Close']) / stock_data['Close']
stock_data['Target'] = 0
stock_data.loc[stock_data['Future_Return'] > target_percent, 'Target'] = 1
stock_data.loc[stock_data['Future_Return'] < -target_percent, 'Target'] = -1
stock_data.dropna(inplace=True)
stock_data.drop(columns=['Future_Close', 'Future_Return'], inplace=True)
features = [
    'Open', 'High', 'Low', 'Close', 'Volume', 'SMA_50', 'RSI_14', 'MACD_12_26_9',
    'MACDh_12_26_9', 'MACDs_12_26_9', 'ATRr_14', 'BBL_20_2.0', 'BBM_20_2.0',
    'BBU_20_2.0', 'BBB_20_2.0', 'BBP_20_2.0', 'OBV', 'STOCHk_14_3_3', 'STOCHd_14_3_3'
]
features = [f for f in features if f in stock_data.columns]
X = stock_data[features]; y = stock_data['Target']
stock_data.to_csv('full_intraday_data_with_features.csv')
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

# --- Step 6: Training the TUNED XGBoost Model ---
y_train_mapped = y_train_resampled.map({-1: 0, 0: 1, 1: 2})

# Initialize the XGBoost Classifier with the BEST hyperparameters
model = XGBClassifier(
    objective='multi:softmax',
    num_class=3,
    use_label_encoder=False,
    eval_metric='mlogloss',
    random_state=42,
    n_jobs=-1,
    # --- THESE ARE THE NEW SETTINGS FROM THE TUNER ---
    learning_rate=0.1,
    max_depth=5,
    n_estimators=200
)

print("\nTraining the TUNED XGBoost model...")
model.fit(X_train_resampled, y_train_mapped)
print("Model training complete.")

# (Evaluation section is the same)
y_test_mapped = y_test.map({-1: 0, 0: 1, 1: 2})
y_pred_mapped = model.predict(X_test)
prediction_map = {0: -1, 1: 0, 2: 1}
y_pred = pd.Series(y_pred_mapped).map(prediction_map)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n--- Model Evaluation (Tuned XGBoost) ---")
print(f"Accuracy: {accuracy:.2f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Sell (-1)', 'Hold (0)', 'Buy (1)'], zero_division=0))

# --- Step 9: Saving the TUNED Model ---
model_filename = 'stock_trading_model_intraday_xgb_tuned.joblib' # New name
print(f"\nSaving model to {model_filename}...")
joblib.dump(model, model_filename)
print("Model saved successfully.")