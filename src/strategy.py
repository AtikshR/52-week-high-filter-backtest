from backtesting import Strategy
from backtesting.lib import crossover
from signals import ema


class EmaCross(Strategy):
    fast = 20
    slow = 50

    def init(self):
        self.fast_ema = self.I(ema, self.data.Close.s, self.fast)
        self.slow_ema = self.I(ema, self.data.Close.s, self.slow)

    def next(self):
        if crossover(self.fast_ema, self.slow_ema):
            self.buy()
        elif crossover(self.slow_ema, self.fast_ema):
            self.position.close()


class BuyAndHold(Strategy):
    def init(self):
        pass

    def next(self):
        if not self.position:
            self.buy()


class EmaCross52wk(EmaCross):
    def next(self):
        if crossover(self.fast_ema, self.slow_ema):
            if self.data.Near52[-1] == 1:
                self.buy()
        elif crossover(self.slow_ema, self.fast_ema):
            self.position.close()
