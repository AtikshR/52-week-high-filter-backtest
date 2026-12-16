from backtesting import Backtest
from data import get_prices
from strategy import EmaCross, BuyAndHold

COLS = ["Return [%]", "Max. Drawdown [%]", "Sharpe Ratio", "# Trades"]

df = get_prices("SPY")

# EMA strategy: keep the Backtest object in `bt` so we can plot it afterwards
bt = Backtest(df, EmaCross, cash=10_000, commission=0.001, finalize_trades=True)
ema_stats = bt.run()

# Buy & hold, run through the same backtester with the same rules and costs
bh_stats = Backtest(df, BuyAndHold, cash=10_000, commission=0.001, finalize_trades=True).run()

print("EMA 20/50:")
print(ema_stats[COLS])
print("\nBuy & Hold:")
print(bh_stats[COLS])

bt.plot()
