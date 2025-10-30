import pandas as pd
import joblib
import matplotlib.pyplot as plt

# --- Load the TUNED Model and the Full Dataset ---
print("Loading TUNED model and data...")

# Load the trained and TUNED XGBoost model
model_filename = 'stock_trading_model_intraday_xgb_tuned.joblib' # <-- UPDATED FILENAME
model = joblib.load(model_filename)

# (The rest of the script is exactly the same)
try:
    full_data = pd.read_csv('full_intraday_data_with_features.csv', index_col='Datetime', parse_dates=True)
except FileNotFoundError:
    print("Error: 'full_intraday_data_with_features.csv' not found.")
    exit()
print("Model and data loaded successfully.")
features = [
    'Open', 'High', 'Low', 'Close', 'Volume', 'SMA_50', 'RSI_14', 'MACD_12_26_9',
    'MACDh_12_26_9', 'MACDs_12_26_9', 'ATRr_14', 'BBL_20_2.0', 'BBM_20_2.0',
    'BBU_20_2.0', 'BBB_20_2.0', 'BBP_20_2.0', 'OBV', 'STOCHk_14_3_3', 'STOCHd_14_3_3'
]
features = [f for f in features if f in full_data.columns]
X_full = full_data[features]
print("Generating predictions for the entire dataset...")
y_pred_mapped = model.predict(X_full)
prediction_map = {0: -1, 1: 0, 2: 1}
full_data['Signal'] = pd.Series(y_pred_mapped, index=X_full.index).map(prediction_map)
print("Predictions generated.")
print("Starting backtesting simulation...")
initial_capital = 100000.0
capital = initial_capital
positions = 0
portfolio_value = []
for i in range(len(full_data)):
    signal = full_data['Signal'].iloc[i]
    price = full_data['Close'].iloc[i]
    if signal == 1 and positions == 0:
        positions = 1
        capital -= price
    elif signal == -1 and positions > 0:
        positions = 0
        capital += price
    current_value = capital + (positions * price)
    portfolio_value.append(current_value)
full_data['Portfolio_Value'] = portfolio_value
print("Backtesting complete.")
final_value = full_data['Portfolio_Value'].iloc[-1]
total_return_pct = ((final_value - initial_capital) / initial_capital) * 100
print(f"\n--- Backtesting Results (Tuned Model) ---")
print(f"Initial Capital: {initial_capital:,.2f} INR")
print(f"Final Portfolio Value: {final_value:,.2f} INR")
print(f"Total Return: {total_return_pct:.2f}%")
plt.figure(figsize=(15, 7))
# CORRECTED LABELS for the plot
plt.plot(full_data['Portfolio_Value'], label='Our Tuned Strategy', color='orange')
buy_and_hold_value = initial_capital / full_data['Close'].iloc[0] * full_data['Close']
plt.plot(buy_and_hold_value, label='Buy and Hold', color='blue')
plt.title('Portfolio Value Over Time (Tuned Model)')
plt.xlabel('Date')
plt.ylabel('Portfolio Value (INR)')
plt.legend()
plt.grid(True)
plt.show()