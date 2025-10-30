import yfinance as yf
import pandas as pd
import pandas_ta as ta
import joblib

# --- Load the Trained Model ---
model_filename = 'stock_trading_model.joblib'
print(f"Loading model: {model_filename}")
model = joblib.load(model_filename)
print("Model loaded successfully.")


# --- Function to Get Latest Data and Make Prediction ---
def get_prediction(ticker_symbol):
    """
    Fetches the latest data for a stock, calculates features,
    and returns the model's prediction.
    """
    print(f"\nFetching latest data for {ticker_symbol}...")
    stock_data = yf.download(ticker_symbol, period="100d", progress=False) # progress=False cleans up output

    if stock_data.empty:
        print(f"No data found for {ticker_symbol}. Exiting.")
        return None

    # --- Feature Engineering (must be IDENTICAL to training) ---
    stock_data.columns = [col[0] for col in stock_data.columns]
    stock_data.ta.sma(length=50, append=True)
    stock_data.ta.rsi(length=14, append=True)
    stock_data.ta.macd(append=True)
    stock_data.ta.atr(append=True)
    stock_data.dropna(inplace=True)

    latest_data = stock_data.iloc[-1:]

    # --- Prepare Data for Prediction ---
    features = [
        'Open', 'High', 'Low', 'Close', 'Volume', 'SMA_50', 'RSI_14',
        'MACD_12_26_9', 'MACDh_12_26_9', 'MACDs_12_26_9', 'ATRr_14'
    ]
    X_latest = latest_data[features]

    # --- Make Prediction ---
    prediction = model.predict(X_latest)
    
    # --- Interpret the Prediction ---
    signal_map = {1: "BUY", 0: "HOLD", -1: "SELL"}
    prediction_signal = signal_map.get(prediction[0], "UNKNOWN")

    print("--- Latest Data Used for Prediction ---")
    print(X_latest)
    print("\n--- Prediction ---")
    print(f"Model prediction for the next 5 days: {prediction_signal} ({prediction[0]})")
    
    return prediction_signal


# --- Main Execution ---
if __name__ == "__main__":
    # This block only runs when you execute predictor.py directly.
    # It will not run when imported by another script.
    ticker = 'RELIANCE.NS'
    get_prediction(ticker)