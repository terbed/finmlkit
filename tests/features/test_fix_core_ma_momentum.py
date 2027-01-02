import numpy as np
import pandas as pd
import pytest

from finmlkit.feature.core.ma import ewma, sma
from finmlkit.feature.core.momentum import roc, rsi_wilder, stoch_k
from finmlkit.feature.core.volatility import true_range
from finmlkit.feature.transforms import RSIWilder, StochK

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


@pytest.mark.parametrize("nan_idx", [[1], [2], [3], [2, 3], [0, 3]])
def test_rsi_wilder_nan_in_first_window_counts_as_no_change(nan_idx):
    window = 3
    close = np.array(
        [10.0, 11.0, 10.5, 12.0, 11.0, 11.5, 13.0, 12.5, 12.0, 14.0]
    )
    close[nan_idx] = np.nan

    # Same rule as after the first window: no change next to a missing close
    diff = np.nan_to_num(np.diff(close))
    start = 1 if np.isnan(close[0]) else 0
    gain = np.maximum(diff[start:start + window], 0.0).mean()
    loss = np.maximum(-diff[start:start + window], 0.0).mean()
    expected = np.full(close.size, np.nan)
    for i in range(start + window, close.size):
        if i > start + window:
            gain = ((window - 1) * gain + max(diff[i - 1], 0.0)) / window
            loss = ((window - 1) * loss + max(-diff[i - 1], 0.0)) / window
        expected[i] = 100.0 * gain / (gain + loss) if loss > 0 else 100.0

    np.testing.assert_allclose(rsi_wilder(close, window), expected)


def _expected_stoch_k(close, low, high, length):
    lowest = pd.Series(low).rolling(length).min()
    highest = pd.Series(high).rolling(length).max()
    return (100.0 * (pd.Series(close) - lowest) / (highest - lowest)).to_numpy()


@pytest.mark.parametrize(
    "col, nan_positions, length",
    [
        ("low", [3], 3),
        ("high", [3], 3),
        ("low", [0, 1], 3),
        ("high", [0], 3),
        ("low", [2, 3], 4),
        ("high", [2, 4], 4),
        ("close", [4], 3),
        ("low", [5], 1),
    ],
)
def test_stoch_k_nan_matches_rolling_minmax(col, nan_positions, length):
    rng = np.random.default_rng(10)
    n = 30
    close = 100.0 + np.cumsum(rng.normal(0.0, 1.0, n))
    high = close + rng.uniform(0.5, 2.0, n)
    low = close - rng.uniform(0.5, 2.0, n)
    data = {"close": close.copy(), "low": low.copy(), "high": high.copy()}
    for pos in nan_positions:
        data[col][pos] = np.nan

    expected = _expected_stoch_k(data["close"], data["low"], data["high"], length)
    result = stoch_k(data["close"], data["low"], data["high"], length)

    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize(
    "low, high, close",
    [
        # NaN in low enters when outgoing bar is not the rolling min, then exits
        (
            np.array([8.0, 10.0, 12.0, np.nan, 13.0, 14.0, 15.0]),
            np.array([15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0]),
            np.array([12.0, 11.0, 14.0, 15.0, 16.0, 17.0, 18.0]),
        ),
        # NaN in high enters when outgoing bar is not the rolling max, then exits
        (
            np.array([8.0, 10.0, 12.0, 13.0, 14.0, 15.0, 16.0]),
            np.array([15.0, 16.0, 22.0, np.nan, 19.0, 20.0, 21.0]),
            np.array([12.0, 11.0, 14.0, 15.0, 16.0, 17.0, 18.0]),
        ),
        # NaN in low enters when outgoing bar is not the min (swallowed by min(lo, low[t])), then exits
        (
            np.array([10.0, 8.0, 12.0, np.nan, 13.0, 14.0, 15.0, 16.0]),
            np.array([15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0]),
            np.array([12.0, 10.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0]),
        ),
    ],
)
def test_stoch_k_nan_entering_and_exiting_window(low, high, close):
    expected = _expected_stoch_k(close, low, high, 3)
    result = stoch_k(close, low, high, 3)

    assert np.isfinite(result[-1])
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_stoch_k_transform_propagates_nan_without_poisoning():
    index = pd.date_range("2024-01-01", periods=7, freq="min")
    df = pd.DataFrame(
        {
            "high": [15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0],
            "low": [8.0, 10.0, 12.0, np.nan, 13.0, 14.0, 15.0],
            "close": [12.0, 11.0, 14.0, 15.0, 16.0, 17.0, 18.0],
        },
        index=index,
    )
    expected = pd.Series(
        _expected_stoch_k(
            df["close"].to_numpy(), df["low"].to_numpy(), df["high"].to_numpy(), 3
        ),
        index=index,
        name="stochk3",
    )
    result = StochK(3)(df)
    pd.testing.assert_series_equal(result, expected)
