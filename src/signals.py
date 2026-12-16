import pandas as pd


def ema(series, span):
    return series.ewm(span=span, adjust=False).mean()


def ema_cross_signal(df, fast=20, slow=50):
    fast_ema = ema(df["Close"], fast)
    slow_ema = ema(df["Close"], slow)
    signal = (fast_ema > slow_ema).astype(int)
    return signal


def near_52wk_high(df, window=252, threshold=0.9):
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
