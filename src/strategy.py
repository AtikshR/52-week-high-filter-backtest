from backtesting import Strategy
from backtesting.lib import crossover


class EmaCross(Strategy):
    def init(self):
        self.fast_ema = self.I(lambda s: s, self.data.Fast.s)
        self.slow_ema = self.I(lambda s: s, self.data.Slow.s)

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
