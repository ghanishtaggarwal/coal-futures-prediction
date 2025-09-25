# test_basic.py
import yfinance as yf
import pandas as pd
import numpy as np

def basic_test():
    print("Basic yfinance test...")
    
    # Test simple data fetch
    try:
        data = yf.download('SPY', period='1mo', progress=False)
        print(f"Success! Got {len(data)} records")
        print(f"Columns: {data.columns.tolist()}")
        
        if 'Adj Close' in data.columns:
            prices = data['Adj Close']
            returns = prices.pct_change().dropna()
            print(f"Calculated {len(returns)} returns")
            print("✅ Basic functionality works!")
        else:
            print("⚠️ 'Adj Close' column missing")
            
    except Exception as e:
        print(f"❌ Test failed: {e}")

if __name__ == "__main__":
    basic_test()