import numpy as np
import pandas as pd
import pytest
import os
#os.environ['NUMBA_DISABLE_JIT'] = '1'  # Disable JIT for testing (we can debug numba functions this way)

from finmlkit.feature.core.utils import comp_lagged_returns
from finmlkit.feature.transforms import ReturnT
from numpy.testing import assert_allclose


def generate_sample_data():
    # Generate a datetime index
    dates = pd.date_range(start='2021-01-01', periods=100, freq='min')  # 1-minute intervals
    n = len(dates)

    # Generate synthetic closing prices
    np.random.seed(42)
    prices = np.cumsum(np.random.randn(n)) + 1000  # Random walk starting from 1000

    # Ensure no zeros in prices to avoid division by zero
    prices = np.abs(prices) + 1

    # Create pandas Series
    close_series = pd.Series(prices, index=dates)

    # Convert timestamps to int64 (nanoseconds since epoch)
    timestamps = dates.view(np.int64)

    # Convert prices to numpy array
    close_array = prices.astype(np.float64)

    return timestamps, close_array, close_series


def alternative_return_calculation(close, days=0, hours=0, minutes=0, seconds=0):
    time_delta = pd.Timedelta(days=days, hours=hours, minutes=minutes, seconds=seconds)
    # Use 'side' parameter to match Numba's 'searchsorted' behavior
    df0 = close.index.searchsorted(close.index - time_delta, side='right') - 1

    # Create a mask for valid indices
    valid_mask = df0 > 0

    # Filter out invalid indices
    df0 = df0[valid_mask]

    # Align indices
    current_indices = np.arange(len(close))[valid_mask]
    lagged_indices = df0

    # Get values
    current_values = close.iloc[current_indices].values
    lagged_values = close.iloc[lagged_indices].values

    # Create a mask for non-zero lagged values to avoid division by zero
    non_zero_mask = lagged_values != 0

    # Compute returns
    returns = pd.Series(np.nan, index=close.index)
    # Only compute returns for non-zero denominators
    valid_current = current_indices[non_zero_mask]
    valid_lagged = lagged_indices[non_zero_mask]
    returns.iloc[valid_current] = close.iloc[valid_current].values / close.iloc[valid_lagged].values - 1

    return returns

def test_returns_equivalence():
    """
    WARNING: The return calculation is hardcoded
    Returns
    -------

    """
    # Generate sample data
    timestamps, close_array, close_series = generate_sample_data()

    # Parameters
    return_window_sec = 1  # For example
    minutes = 1

    # Compute returns in Numba function
    returns_numba = comp_lagged_returns(timestamps, close_array, return_window_sec, is_log=False)

    # Compute returns in pandas function
    returns_pandas = alternative_return_calculation(close_series, days=0, hours=0, minutes=minutes, seconds=0)

    # Align and compare returns
    returns_numba_series = pd.Series(returns_numba, index=close_series.index)
    common_index = returns_pandas.dropna().index.intersection(returns_numba_series.dropna().index)
    returns_pandas_clean = returns_pandas.loc[common_index]
    returns_numba_clean = returns_numba_series.loc[common_index]

    # Assert that the returns are close
    assert_allclose(returns_numba_clean.values, returns_pandas_clean.values, rtol=1e-5, atol=1e-8)


# Test with a large return window
def test_returns_equivalence_large_return_window():
    """
    Test the functions with a large return window.
    """
    # Generate regular data
    dates = pd.date_range(start='2021-01-01', periods=2000, freq='min')  # 1-minute intervals
    n = len(dates)

    # Generate synthetic closing prices
    np.random.seed(78)
    prices = np.cumsum(np.random.randn(n)) + 100

    # Ensure no zeros in prices
    prices = np.abs(prices) + 1

    close_series = pd.Series(prices, index=dates)
    timestamps = dates.view(np.int64)

    # Parameters
    return_window_sec = 3600  # 1 hour

    # Compute returns in both functions
    returns_numba = comp_lagged_returns(timestamps, prices, return_window_sec, is_log=False)
    returns_pandas = alternative_return_calculation(close_series, seconds=return_window_sec)

    # Align and compare returns
    returns_numba_series = pd.Series(returns_numba, index=dates)
    common_index = returns_pandas.dropna().index.intersection(returns_numba_series.dropna().index)
    assert_allclose(returns_numba_series.loc[common_index], returns_pandas.loc[common_index], rtol=1e-5, atol=1e-8)

# Test with zero return window
def test_returns_zero_return_window():
    """
    Test the functions with a zero return window, expecting a ValueError.
    """
    # Generate regular data
    dates = pd.date_range(start='2021-01-01', periods=10, freq='min')
    n = len(dates)
    prices = np.arange(1, n + 1)

    close_series = pd.Series(prices, index=dates)
    timestamps = dates.view(np.int64)

    # Parameters
    return_window_sec = 0

    # Test Numba function raises ValueError
    with pytest.raises(ValueError):
        comp_lagged_returns(timestamps, prices, return_window_sec, is_log=False)

# Test with data containing NaNs
def test_returns_data_with_nans():
    """
    Test the functions with data that includes NaNs in prices.
    """
    # Generate regular data
    dates = pd.date_range(start='2021-01-01', periods=100, freq='min')
    n = len(dates)

    # Generate prices with NaNs
    np.random.seed(123)
    prices = np.cumsum(np.random.randn(n)) + 100
    prices[::10] = np.nan  # Set every 10th price to NaN

    close_series = pd.Series(prices, index=dates)
    timestamps = dates.view(np.int64)

    # Handle NaNs in prices (Numba function may not handle NaNs)
    # For testing purposes, we'll fill NaNs with the last valid price
    prices_filled = pd.Series(prices).ffill().values

    # Parameters
    return_window_sec = 60

    # Compute returns in both functions
    returns_numba = comp_lagged_returns(timestamps, prices_filled, return_window_sec, is_log=False)
    returns_pandas = alternative_return_calculation(close_series.ffill(), seconds=return_window_sec)

    # Align and compare returns, allowing NaNs
    returns_numba_series = pd.Series(returns_numba, index=dates)
    common_index = returns_pandas.index.intersection(returns_numba_series.index)
    assert_allclose(returns_numba_series.loc[common_index], returns_pandas.loc[common_index], rtol=1e-5, atol=1e-8, equal_nan=True)


# Test with truly irregular data
def test_returns_equivalence_irregular_data():
    """
    Test the functions with truly irregular data, simulating volume bar or tick data.
    """
    # Generate truly irregular timestamps
    np.random.seed(42)
    n = 1000  # Number of data points

    # Simulate inter-arrival times (in seconds) from an exponential distribution
    inter_arrival_times = np.random.exponential(scale=30, size=n)  # Average of 30 seconds between events

    # Generate timestamps by cumulatively summing the inter-arrival times
    timestamps_sec = np.cumsum(inter_arrival_times)

    # Convert timestamps to pandas datetime index
    start_time = pd.Timestamp('2021-01-01')
    timestamps = start_time + pd.to_timedelta(timestamps_sec, unit='s')

    # Generate synthetic closing prices
    prices = np.cumsum(np.random.randn(n)) + 100  # Random walk starting from 100

    # Ensure prices are positive to avoid division by zero or negative prices
    prices = np.abs(prices) + 1

    # Create pandas Series
    close_series = pd.Series(prices, index=timestamps)

    # Convert timestamps to int64 (nanoseconds since epoch) for Numba function
    timestamps_ns = timestamps.view(np.int64)

    # Parameters
    return_window_sec = 60  # 1 minutes

    # Compute returns in both functions
    returns_numba = comp_lagged_returns(timestamps_ns, prices, return_window_sec, is_log=False)
    returns_pandas = alternative_return_calculation(close_series, seconds=return_window_sec)

    # Align and compare returns
    returns_numba_series = pd.Series(returns_numba, index=timestamps)
    common_index = returns_pandas.dropna().index.intersection(returns_numba_series.dropna().index)
    returns_numba_clean = returns_numba_series.loc[common_index]
    returns_pandas_clean = returns_pandas.loc[common_index]

    # Assert that the returns are close
    assert_allclose(returns_numba_clean.values, returns_pandas_clean.values, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("freq, window_us", [("1us", 1), ("100us", 100), ("300us", 300)])
def test_lagged_returns_modern_nanosecond_timestamps(freq, window_us):
    dates = pd.date_range(start="2024-01-01 09:30:00", periods=200, freq=freq)
    prices = np.arange(1.0, len(dates) + 1.0, dtype=np.float64)
    timestamps = dates.as_unit("ns").asi8

    result = comp_lagged_returns(timestamps, prices, window_us * 1e-6, is_log=False)
    expected = np.r_[np.nan, 1.0 / np.arange(1, len(dates))]

    assert_allclose(result, expected, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_lagged_returns_exact_nanosecond_window_boundary():
    base = pd.Timestamp("2024-01-01").value
    offsets_ns = np.array(
        [0, 50, 100, 999_999_900, 1_000_000_000, 1_000_000_100],
        dtype=np.int64,
    )
    timestamps = base + offsets_ns
    close = np.array([100.0, 101.0, 102.0, 103.0, 104.0, 108.0], dtype=np.float64)

    # At +999_999_900ns (< 1s), no earlier observation is <= target_time (-100ns), so NaN.
    # At +1_000_000_000ns (== 1s), lag is index 0 (100.0).
    # At +1_000_000_100ns, lag is index 2 (102.0).
    expected = np.array(
        [np.nan, np.nan, np.nan, np.nan, 104.0 / 100.0 - 1.0, 108.0 / 102.0 - 1.0]
    )

    for is_log in (False, True):
        result = comp_lagged_returns(timestamps, close, 1.0, is_log=is_log)
        exp = np.log1p(expected) if is_log else expected
        assert_allclose(result, exp, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_lagged_returns_epoch_translation_invariance():
    offsets_ns = np.array([0, 100_000, 200_000, 300_000, 400_000], dtype=np.int64)
    close = np.array([100.0, 102.0, 101.0, 105.0, 103.0], dtype=np.float64)
    epoch = pd.Timestamp("2024-06-01").value

    for window_sec in (1e-6, 1e-4, 1e-3, 1.0):
        r_epoch = comp_lagged_returns(offsets_ns, close, window_sec, is_log=False)
        r_modern = comp_lagged_returns(
            epoch + offsets_ns, close, window_sec, is_log=False
        )
        assert_allclose(r_modern, r_epoch, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_lagged_returns_empty_input():
    result = comp_lagged_returns(
        np.array([], dtype=np.int64),
        np.array([], dtype=np.float64),
        1.0,
        is_log=False,
    )
    assert result.size == 0
    assert result.dtype == np.float64


def test_returnt_transform_modern_submillisecond_precision():
    dates = pd.date_range(start="2024-01-01 09:30:00", periods=50, freq="100us")
    df = pd.DataFrame(
        {"close": np.arange(1.0, len(dates) + 1.0, dtype=np.float64)}, index=dates
    )

    result = ReturnT(pd.Timedelta(microseconds=100))(df)
    expected = np.r_[np.nan, 1.0 / np.arange(1, len(dates))]

    assert_allclose(result.to_numpy(), expected, rtol=1e-12, atol=1e-12, equal_nan=True)