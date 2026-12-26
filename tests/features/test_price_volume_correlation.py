"""
Tests for price-volume correlation features
"""
import numpy as np
import pandas as pd
import pytest
from datetime import datetime, timedelta

from finmlkit.feature.core.correlation import rolling_price_volume_correlation
from finmlkit.feature.transforms import PriceVolumeCorrelation


def test_rolling_price_volume_correlation_basic():
    """Test basic functionality of rolling price-volume correlation calculation"""
    # Create sample data with known correlation patterns
    price = np.array([10.0, 11.0, 12.0, 11.5, 11.0, 10.5, 11.0, 12.0, 13.0, 12.5])
    volume = np.array([100.0, 110.0, 120.0, 115.0, 105.0, 95.0, 105.0, 110.0, 120.0, 115.0])

    # Window size of 3
    result = rolling_price_volume_correlation(price, volume, 3)

    # First window-1 results should be NaN
    assert np.isnan(result[0])
    assert np.isnan(result[1])

    # Verify the rest have valid correlation values
    for i in range(3, len(result)):
        assert not np.isnan(result[i])
        assert -1.0 <= result[i] <= 1.0  # Correlation values should be in [-1, 1]


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_rolling_price_volume_correlation_perfect(sign):
    """Returns that are linear in volume are perfectly correlated with it"""
    volume = np.array([100.0, 130.0, 110.0, 170.0, 140.0, 190.0, 120.0, 160.0, 180.0, 150.0, 105.0, 175.0])
    price = 10.0 * np.cumprod(1.0 + sign * 1e-4 * volume)
    df = pd.DataFrame({'close': price, 'volume': volume})
    expected = df['close'].pct_change().rolling(4).corr(df['volume'])

    result = rolling_price_volume_correlation(price, volume, 4)

    np.testing.assert_allclose(result[4:], sign, atol=1e-9)
    np.testing.assert_allclose(result, expected, atol=1e-9)
    np.testing.assert_allclose(PriceVolumeCorrelation(window=4)._pd(df), expected, atol=1e-9)


@pytest.mark.parametrize("window", [3, 4])
@pytest.mark.parametrize("volume_step", [1.0, -1.0])
def test_rolling_price_volume_correlation_monotonic_inputs(window, volume_step):
    """Monotonic price and volume do not imply a perfect correlation of returns and volume"""
    price = np.array([100.0, 101.0, 103.0, 104.0, 108.0, 109.0, 110.0, 115.0, 116.0, 117.0, 118.0, 119.0])
    volume = 300.0 + volume_step * np.array(
        [1.0, 2.0, 3.0, 50.0, 51.0, 52.0, 53.0, 54.0, 200.0, 201.0, 202.0, 203.0])
    df = pd.DataFrame({'close': price, 'volume': volume})
    expected = df['close'].pct_change().rolling(window).corr(df['volume'])

    np.testing.assert_allclose(rolling_price_volume_correlation(price, volume, window), expected, atol=1e-9)
    np.testing.assert_allclose(PriceVolumeCorrelation(window=window)._pd(df), expected, atol=1e-9)


def test_rolling_price_volume_correlation_nan_handling():
    """Test NaN handling in correlation calculation"""
    # Create data with NaN values
    price = np.array([10.0, 11.0, np.nan, 13.0, 14.0, 15.0, 16.0, np.nan, 18.0, 19.0])
    volume = np.array([100.0, 110.0, 120.0, 130.0, np.nan, 150.0, 160.0, 170.0, 180.0, np.nan])

    # Window size of 4
    result = rolling_price_volume_correlation(price, volume, 4)

    # Check that NaN values are handled correctly
    for i in range(len(result)):
        if i < 4:  # First window-1 values are always NaN
            assert np.isnan(result[i])
        elif np.isnan(price[i]) or np.isnan(volume[i]):
            # Result should be NaN if input at current position is NaN
            assert np.isnan(result[i])


def test_rolling_price_volume_correlation_small_window():
    """Test with a small window size"""
    price = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
    volume = np.array([100.0, 110.0, 120.0, 130.0, 140.0])

    # Window size of 2
    result = rolling_price_volume_correlation(price, volume, 2)

    # First window-1 results should be NaN
    assert np.isnan(result[0])
    assert not np.isnan(result[2])  # Should have valid values from index 2 onward


def test_rolling_price_volume_correlation_zero_price():
    """Test handling of zero prices (which would cause division by zero in returns calculation)"""
    price = np.array([10.0, 0.0, 12.0, 13.0, 14.0, 15.0, 16.0, 0.0, 18.0, 19.0])
    volume = np.array([100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0, 180.0, 190.0])

    # Window size of 4
    result = rolling_price_volume_correlation(price, volume, 4)

    # The function should handle zero prices by marking the returns as NaN
    assert np.isnan(result[2])  # Result at index 2 should include a NaN return due to zero price at index 1


def test_transform_basic():
    """Test the PriceVolumeCorrelation transform class"""
    # Create sample data
    dates = [datetime(2025, 6, 1) + timedelta(days=i) for i in range(10)]
    df = pd.DataFrame({
        'close': [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0],
        'volume': [100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0, 180.0, 190.0]
    }, index=dates)

    # Test standard transform
    transform = PriceVolumeCorrelation(window=4)
    result = transform(df)

    # Column name should match the pattern
    assert result.name == 'corr_pv_4'

    # Compare with direct calculation
    expected = rolling_price_volume_correlation(df['close'].values, df['volume'].values, 4)
    for i in range(len(expected)):
        if np.isnan(expected[i]):
            assert np.isnan(result.iloc[i])
        else:
            assert result.iloc[i] == pytest.approx(expected[i])


def test_transform_custom_columns():
    """Test the transform with custom column names"""
    # Create sample data with custom column names
    dates = [datetime(2025, 6, 1) + timedelta(days=i) for i in range(10)]
    df = pd.DataFrame({
        'price': [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0],
        'vol': [100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0, 180.0, 190.0]
    }, index=dates)

    # Test transform with custom column names
    transform = PriceVolumeCorrelation(window=4, input_cols=['price', 'vol'])
    result = transform(df)

    # Column name should match the pattern
    assert result.name == 'corr_pv_4'

    # Compare with direct calculation
    expected = rolling_price_volume_correlation(df['price'].values, df['vol'].values, 4)
    for i in range(len(expected)):
        if np.isnan(expected[i]):
            assert np.isnan(result.iloc[i])
        else:
            assert result.iloc[i] == pytest.approx(expected[i])


def test_transform_pandas_impl():
    """Test the pandas implementation of the transform"""
    # Create sample data
    dates = [datetime(2025, 6, 1) + timedelta(days=i) for i in range(10)]
    df = pd.DataFrame({
        'close': [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0],
        'volume': [100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0, 180.0, 190.0]
    }, index=dates)

    # Calculate using pandas implementation
    transform = PriceVolumeCorrelation(window=4)
    result_pd = transform._pd(df)

    # Calculate using numba implementation
    result_nb = transform._nb(df)

    # Both implementations should produce the same results
    for i in range(len(result_pd)):
        if np.isnan(result_pd.iloc[i]):
            assert np.isnan(result_nb.iloc[i])
        else:
            assert result_pd.iloc[i] == pytest.approx(result_nb.iloc[i])


if __name__ == '__main__':
    pytest.main()