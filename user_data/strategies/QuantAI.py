from freqtrade.strategy import IStrategy
import talib.abstract as ta
from pandas import DataFrame
class QuantAI(IStrategy):
    timeframe = "5m"
    can_short = True
    startup_candle_count = 40
    stoploss = -0.02
    minimal_roi = {"0": 0.06}
    def feature_engineering_expand_all(self, dataframe, period, **kwargs):
        dataframe["%-rsi"] = ta.RSI(dataframe, timeperiod=period)
        dataframe["%-ema_ratio"] = dataframe["close"] / ta.EMA(dataframe, timeperiod=period)
        return dataframe
    def feature_engineering_expand_basic(self, dataframe, **kwargs):
        dataframe["%-return"] = dataframe["close"].pct_change()
        dataframe["%-volume"] = dataframe["volume"]
        return dataframe
    def set_freqai_targets(self, dataframe, **kwargs):
        dataframe["&-return"] = dataframe["close"].shift(-12) / dataframe["close"] - 1
        return dataframe
    def populate_indicators(self, dataframe, metadata):
        return self.freqai.start(dataframe, metadata, self)
    def populate_entry_trend(self, dataframe, metadata):
        dataframe.loc[(dataframe["do_predict"] == 1) & (dataframe["&-return"] > 0.008) & (dataframe["volume"] > 0), "enter_long"] = 1
        dataframe.loc[(dataframe["do_predict"] == 1) & (dataframe["&-return"] < -0.008) & (dataframe["volume"] > 0), "enter_short"] = 1
        return dataframe
    def populate_exit_trend(self, dataframe, metadata):
        dataframe.loc[(dataframe["do_predict"] == 1) & (dataframe["&-return"] < 0), "exit_long"] = 1
        dataframe.loc[(dataframe["do_predict"] == 1) & (dataframe["&-return"] > 0), "exit_short"] = 1
        return dataframe
