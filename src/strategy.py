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