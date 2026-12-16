# Pure signal functions: a price DataFrame goes in, a 0/1 series comes out.
# Nothing in this file knows about backtesting.py or any broker.
#
# Day 2 hypothesis (fixed BEFORE testing, threshold not tuned afterwards):
#   EMA buys taken when the close is within 10% of its 52-week high
#   (close / 252-day high >= 0.9) do better than plain EMA buys, because
#   traders anchor to the old high and underreact to good news, so the
#   trend keeps drifting up after the breakout.

import pandas as pd

def ema(series, span):
    return series.ewm(span=span, adjust=False).mean()

def ema_cross_signal(df, fast=20, slow=50):
    """1 on days the fast EMA is above the slow EMA, else 0."""
    fast_ema = ema(df["Close"], fast)
    slow_ema = ema(df["Close"], slow)
    signal = (fast_ema > slow_ema).astype(int)
    return signal

def near_52wk_high(df, window=252, threshold=0.9):
    """1 on days close / rolling 52-week high >= threshold, else 0.

    The rolling max includes today's close, which is known at today's close;
    any trade happens at the next open, so there is no look-ahead.
    The first window-1 days have no full year of history: they come out as 0.
    """
    rolling_high = df["Close"].rolling(window).max()
    ratio = df["Close"] / rolling_high
    return (ratio >= threshold).astype(int)

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from data import get_prices

    df = get_prices("SPY")
    df["EMA20"] = ema(df["Close"], 20)
    df["EMA50"] = ema(df["Close"], 50)
    df["Signal"] = ema_cross_signal(df)

    print(df.tail())
    print(df["Signal"].value_counts())

    df[["Close", "EMA20", "EMA50"]].plot(figsize=(12, 5), title="SPY with EMA20/50")
    plt.show()