import pandas as pd
from backtesting import Backtest
from data import get_prices, TICKERS
from strategy import EmaCross, BuyAndHold

rows = []

for ticker in TICKERS:
    df = get_prices(ticker)
    ema_stats = Backtest(df, EmaCross,   cash=10_000, commission=0.001, finalize_trades=True).run()
    bh_stats  = Backtest(df, BuyAndHold, cash=10_000, commission=0.001, finalize_trades=True).run()

    rows.append({
        "Ticker":       ticker,
        "EMA Ret %":    ema_stats["Return [%]"],
        "B&H Ret %":    bh_stats["Return [%]"],
        "EMA MaxDD %":  ema_stats["Max. Drawdown [%]"],
        "B&H MaxDD %":  bh_stats["Max. Drawdown [%]"],
        "EMA Sharpe":   ema_stats["Sharpe Ratio"],
        "B&H Sharpe":   bh_stats["Sharpe Ratio"],
        "EMA Trades":   ema_stats["# Trades"],
    })

table = pd.DataFrame(rows).set_index("Ticker").round(2)
print(table)