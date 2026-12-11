import yfinance as yf
import pandas as pd

TICKERS = ["SPY", "QQQ", "DIA", "NVDA", "XOM", "INTC"]

def get_prices(ticker, start="2015-01-01", end="2026-12-01"):
    df = yf.download(ticker, start=start, end=end, auto_adjust=True)
    # yfinance sometimes returns two-level column names like ('Close', 'AAPL').
    # If so, keep only the first level.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna()
    return df

if __name__ == "__main__":
    for ticker in TICKERS:
        df = get_prices(ticker)
        print(df.head(),df.shape)