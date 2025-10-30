# Import the function we created in our other file.
from predictor import get_prediction
import time

def run_bot():
    """
    The main function for the trading bot.
    """
    print("--- Trading Bot Initialized ---")
    
    # Define the stock we want to trade.
    ticker_to_trade = 'RELIANCE.NS'
    
    print(f"Analyzing {ticker_to_trade}...")
    
    # Get the latest signal from our predictor.
    signal = get_prediction(ticker_to_trade)
    
    print(f"\n--- Bot Decision ---")
    if signal == "BUY":
        print("Decision: Execute BUY order. (Dummy)")
        # In the future, code to interact with a broker's API would go here.
    elif signal == "SELL":
        print("Decision: Execute SELL order. (Dummy)")
        # In the future, code to interact with a broker's API would go here.
    else: # This covers "HOLD" or any None/UNKNOWN signal
        print("Decision: Do nothing.")
        
    print("\nBot has finished its run.")


# --- Main Execution ---
if __name__ == "__main__":
    run_bot()