from backtesting import Strategy
from backtesting.lib import crossover
from signals import ema

class EmaCross(Strategy):
    fast = 20
    slow = 50

    def init(self):
        # self.I(...) tells backtesting.py "this is an indicator, compute it once and plot it"
        # .s turns backtesting's price array into a pandas Series, so your ema() works on it
        self.fast_ema = self.I(ema, self.data.Close.s, self.fast)
        self.slow_ema = self.I(ema, self.data.Close.s, self.slow)

    def next(self):
        # runs once per day, in order: it can only see data up to today
        if crossover(self.fast_ema, self.slow_ema):
            self.buy()
        elif crossover(self.slow_ema, self.fast_ema):
            self.position.close()

class BuyAndHold(Strategy):
    def init(self):
        pass                      # no indicators needed

    def next(self):
        if not self.position:     # if we don't own anything yet...
            self.buy()           # ...buy, and never sell

class EmaCross52wk(EmaCross):
    """EMA 20/50 cross, but a buy is only taken if, on the signal day, the close
    is near its 52-week high (Near52 == 1, computed in signals.near_52wk_high).

    Exits are unchanged: sell when EMA20 crosses below EMA50.
    If a cross happens while price is far from its high, that buy is skipped,
    and the strategy waits for the next cross.
    The data passed to Backtest must contain a 'Near52' column.
    """

    def next(self):
        if crossover(self.fast_ema, self.slow_ema):
            if self.data.Near52[-1] == 1:
                self.buy()
        elif crossover(self.slow_ema, self.fast_ema):
            self.position.close()
