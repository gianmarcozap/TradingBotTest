"""
macd_strategies.py: MACD strategies adapted for Polymarket probability data (0-1 range).
"""
import pandas as pd
import pandas_ta as ta
import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def get_macd(close: pd.Series, fast: int, slow: int, signal: int):
    """
    Calculates MACD components using pandas-ta.
    Returns: macd_line, macd_hist, macd_signal as pandas Series.
    """
    macd_df = ta.macd(close, fast=fast, slow=slow, signal=signal)
    if macd_df is None or macd_df.empty:
        zeros = pd.Series(np.zeros(len(close)), index=close.index)
        return zeros, zeros, zeros
    macd_line = macd_df.iloc[:, 0].fillna(0)
    macd_hist = macd_df.iloc[:, 1].fillna(0)
    macd_signal = macd_df.iloc[:, 2].fillna(0)
    return macd_line, macd_hist, macd_signal


def strategy1_signals(close: pd.Series):
    """
    Strategy 1: MACD(3/15/3) Histogram crossover at 0.
    Entry: histogram crosses from <=0 to >0
    Exit:  histogram crosses from >=0 to <0
    Optimized for probability range (0-1).
    """
    _, hist, _ = get_macd(close, fast=3, slow=15, signal=3)
    entries = (hist > 0) & (hist.shift(1) <= 0)
    exits = (hist < 0) & (hist.shift(1) >= 0)
    return entries.fillna(False), exits.fillna(False)


def strategy2_signals(close: pd.Series):
    """
    Strategy 2: MACD(4/16/3) Line vs Signal crossover.
    Entry: MACD line crosses above signal
    Exit:  MACD line crosses below signal
    """
    line, _, signal_line = get_macd(close, fast=4, slow=16, signal=3)
    entries = (line > signal_line) & (line.shift(1) <= signal_line.shift(1))
    exits = (line < signal_line) & (line.shift(1) >= signal_line.shift(1))
    return entries.fillna(False), exits.fillna(False)


def strategy3_signals(close: pd.Series, threshold: float = 0.05):
    """
    Strategy 3: MACD(6/20/5) Histogram > threshold — Sniper.
    Entry: histogram crosses above threshold (high conviction in probability shift)
    Exit:  histogram falls below 0
    Threshold of 0.05 = 5% probability shift conviction.
    Works in 0-1 probability space, not price space.
    """
    _, hist, _ = get_macd(close, fast=6, slow=20, signal=5)
    entries = (hist > threshold) & (hist.shift(1) <= threshold)
    exits = (hist < 0) & (hist.shift(1) >= 0)
    return entries.fillna(False), exits.fillna(False)
