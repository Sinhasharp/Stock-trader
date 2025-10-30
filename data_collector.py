import yfinance as yf
import pandas as pd
import pandas_ta as ta

# Set pandas display options
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

# Define the stock ticker
ticker_symbol = 'RELIANCE.NS'

# Download historical data
stock_data = yf.download(ticker_symbol, start='2020-01-01', end='2025-10-15')

# --- DATA CLEANING ---
stock_data.columns = [col[0] for col in stock_data.columns]


# --- FEATURE ENGINEERING ---
# Calculate SMA and RSI
stock_data.ta.sma(length=50, append=True)
stock_data.ta.rsi(length=14, append=True)


# --- CREATE THE TARGET VARIABLE ---
# We define our target based on future price movement.
future_days = 5
target_percent = 0.02 # This is 2%

# Calculate the future closing price by shifting the 'Close' price column upwards.
stock_data['Future_Close'] = stock_data['Close'].shift(-future_days)

# Calculate the percentage change between the current close and the future close.
stock_data['Future_Return'] = (stock_data['Future_Close'] - stock_data['Close']) / stock_data['Close']

# Create our target column 'Target'. Default action is 'Hold' (0).
stock_data['Target'] = 0
# If the future return is greater than our target percentage, set Target to 'Buy' (1).
stock_data.loc[stock_data['Future_Return'] > target_percent, 'Target'] = 1
# If the future return is less than the negative of our target, set Target to 'Sell' (-1).
stock_data.loc[stock_data['Future_Return'] < -target_percent, 'Target'] = -1


# --- FINAL DATA CLEANUP ---
# The model cannot be trained with missing values (NaN).
# NaNs were created at the start by the indicators and at the end by our target creation.
# So, we drop all rows that have any NaN values.
stock_data.dropna(inplace=True)

# We don't need these columns for training, so we can drop them.
stock_data.drop(columns=['Future_Close', 'Future_Return'], inplace=True)


# --- VERIFICATION ---
print("--- Final Data (last 10 rows) ---")
print(stock_data.tail(10))

print("\n--- Target Distribution ---")
# Let's see how many Buy, Sell, and Hold signals we generated.
print(stock_data['Target'].value_counts())