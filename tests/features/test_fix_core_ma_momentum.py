import numpy as np
import pandas as pd
import pytest

from finmlkit.feature.core.ma import ewma, sma
from finmlkit.feature.core.momentum import roc, rsi_wilder
from finmlkit.feature.core.volatility import true_range
from finmlkit.feature.transforms import RSIWilder

TRADES = np.array([3, 4, 4, 5, 7, 8, 9, 10], dtype=np.int64)


def test_sma_integer_input():
    expected = pd.Series(TRADES).rolling(3).mean()
    np.testing.assert_allclose(sma(TRADES, 3), expected)


def test_roc_integer_input():
    expected = pd.Series(TRADES).pct_change(1) * 100
    np.testing.assert_allclose(roc(TRADES, 1), expected)


def test_true_range_integer_input():
    high, low, close = TRADES + 2, TRADES - 1, TRADES
    result = true_range(high, low, close)
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, true_range(high * 1.0, low * 1.0, close * 1.0))


@pytest.mark.parametrize("nan_idx", [[0], [0, 1, 2], [4], [0, 5, 6, 7, 12]])
def test_ewma_nan_matches_pandas(nan_idx):
    y = np.random.default_rng(0).normal(size=30)
    y[nan_idx] = np.nan
    np.testing.assert_allclose(ewma(y, 3), pd.Series(y).ewm(span=3).mean())


@pytest.mark.parametrize("close", [
    np.arange(1.0, 8.0),
    np.full(7, 5.0),
    np.array([1.0, 2.0, 3.0, 4.0, 3.5, 5.0, 6.0]),
])
def test_rsi_wilder_without_losses_matches_pandas_backend(close):
    result = rsi_wilder(close, 3)
    assert result[3] == 100.0
    np.testing.assert_allclose(result, RSIWilder(3)._pd(pd.DataFrame({"close": close})))
