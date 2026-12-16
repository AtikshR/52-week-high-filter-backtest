from pathlib import Path

import yfinance as yf
import pandas as pd

TICKERS = ["SPY", "QQQ", "DIA", "NVDA", "XOM", "INTC"]

# Full history we ever need. 2014 is one extra year so the 52-week high
# already has a full year of data on the first day we trade (2015-01-01).
HISTORY_START = "2014-01-01"
HISTORY_END = "2026-12-01"

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def download(ticker):
    """Download the full adjusted history for one ticker from yfinance."""
    df = yf.download(ticker, start=HISTORY_START, end=HISTORY_END,
                     auto_adjust=True, progress=False)
    # yfinance sometimes returns two-level column names like ('Close', 'AAPL').
    # If so, keep only the first level.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


def get_prices(ticker, start="2015-01-01", end="2026-12-01"):
    """Prices for start <= date < end. Downloads once, then reads data/<ticker>.csv."""
    path = DATA_DIR / f"{ticker}.csv"
    if path.exists():
        df = pd.read_csv(path, index_col=0, parse_dates=True)
    else:
        df = download(ticker)
        DATA_DIR.mkdir(exist_ok=True)
        df.to_csv(path)
    # end is exclusive, same as yf.download
    return df[(df.index >= start) & (df.index < end)].copy()


if __name__ == "__main__":
    for ticker in TICKERS:
        df = get_prices(ticker)
        print(ticker, df.index[0].date(), df.index[-1].date(), df.shape)
