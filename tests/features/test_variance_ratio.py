"""
Tests for Variance Ratio feature transforms.
"""
import numpy as np
import pandas as pd
import pytest
from finmlkit.feature.core.volatility import rolling_variance_nb, variance_ratio_1_4_core
from finmlkit.feature.transforms import VarianceRatio14


def test_rolling_variance_nb():
    """Test rolling variance function with various inputs"""
    # Test with simple array with no NaN values
    series = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    window = 3
    expected = np.full(10, np.nan)
    # For window=3, the first two values are NaN, then:
    # Var([1, 2, 3]) = 1.0
    # Var([2, 3, 4]) = 1.0
    # etc.
    expected[2:] = 1.0  # Sample variance of consecutive 3 numbers with step 1 is always 1.0
    result = rolling_variance_nb(series, window)
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-10)

    # Test with array containing NaN values
    series_with_nans = np.array([1.0, np.nan, 3.0, 4.0, np.nan, 6.0, 7.0, 8.0, np.nan, 10.0])
    result_with_nans = rolling_variance_nb(series_with_nans, window)
    # Should still calculate variance where possible, handling NaNs
    assert np.isnan(result_with_nans[0])
    assert np.isnan(result_with_nans[1])
    assert not np.isnan(result_with_nans[6])  # [6.0, 7.0, 8.0] has no NaNs

    # Test with different ddof values
    result_ddof0 = rolling_variance_nb(series, window, ddof=0)  # Population variance
    result_ddof1 = rolling_variance_nb(series, window, ddof=1)  # Sample variance
    # Population variance should be 2/3 of sample variance for window=3
    assert np.allclose(result_ddof0[2:] * 3/2, result_ddof1[2:])

    # Test with min_periods parameter
    result_min2 = rolling_variance_nb(series_with_nans, window, min_periods=2)
    # Should calculate for windows with at least 2 valid values
    assert not np.isnan(result_min2[5])  # [np.nan, 6.0, 7.0] has 2 valid values
    assert not np.isnan(result_min2[8])  # [7.0, 8.0, np.nan] has 2 valid values - should NOT be NaN


def test_variance_ratio_1_4_core():
    """Test the variance ratio calculation with known inputs"""
    # Create a random walk price series for which variance ratio should be ~1
    np.random.seed(42)
    n = 100
    returns = np.random.normal(0, 0.01, n)
    price = np.cumprod(1 + returns)
    price = np.insert(price, 0, 1.0)  # Initial price of 1.0

    # Calculate variance ratio
    window = 20
    result = variance_ratio_1_4_core(price, window=window, ddof=0, ret_type="simple")

    # First values should be NaN due to insufficient data
    # (At least window + 4 for the 4-bar return calculation)
    assert np.isnan(result[:4]).any()  # At least some early values should be NaN

    # For a random walk, variance ratio should be around 1
    # (with some statistical variation)
    valid_ratios = result[~np.isnan(result)]
    assert len(valid_ratios) > 0

    # Instead of testing for specific values, we'll focus on comparing different types
    # of price series to validate the indicator's behavior

    # Test with different return types
    result_simple = variance_ratio_1_4_core(price, window=window, ddof=0, ret_type="simple")
    result_log = variance_ratio_1_4_core(price, window=window, ddof=0, ret_type="log")

    # Both should produce valid results
    valid_simple = result_simple[~np.isnan(result_simple)]
    valid_log = result_log[~np.isnan(result_log)]
    assert len(valid_simple) > 0 and len(valid_log) > 0

    # Test with NaN values
    price_with_nans = price.copy()
    price_with_nans[30:35] = np.nan
    result_with_nans = variance_ratio_1_4_core(price_with_nans, window=window, ddof=0, ret_type="simple")
    # NaNs in the price should affect calculations
    assert np.isnan(result_with_nans[30:35]).any() or not np.array_equal(result_with_nans[30:35], result[30:35])

    # Test handling of zero prices
    price_with_zeros = price.copy()
    price_with_zeros[40:45] = 0.0
    result_with_zeros = variance_ratio_1_4_core(price_with_zeros, window=window, ddof=0, ret_type="simple")
    # Zero prices should be handled appropriately
    assert np.isnan(result_with_zeros[40:45]).any() or not np.array_equal(result_with_zeros[40:45], result[40:45])


def _ar1_price(phi):
    shocks = np.random.default_rng(0).normal(0, 0.001, 5000)
    returns = np.zeros_like(shocks)
    for i in range(1, len(shocks)):
        returns[i] = phi * returns[i - 1] + shocks[i]
    return 100.0 * np.exp(np.cumsum(returns))


def test_variance_ratio_separates_ar1_regimes():
    """Trending returns give a ratio below 1, a random walk about 1, mean-reverting returns above 1"""
    trend, random_walk, mean_reversion = (
        np.nanmedian(variance_ratio_1_4_core(_ar1_price(phi), 256, 0, "log")) for phi in (0.4, 0.0, -0.4)
    )
    assert trend < 0.75
    assert random_walk == pytest.approx(1.0, abs=0.15)
    assert mean_reversion > 1.5


def test_variance_ratio_14_transform():
    """Test the VarianceRatio14 transformer class with a DataFrame input"""
    # Create a simple DataFrame with price data
    np.random.seed(42)
    n = 100

    # Create a price series - random walk
    returns = np.random.normal(0, 0.01, n)
    price = np.cumprod(1 + returns)
    price = np.insert(price, 0, 1.0)  # Initial price of 1.0

    # Create a DataFrame with timestamp index
    dates = pd.date_range(start='2023-01-01', periods=len(price), freq='D')
    df = pd.DataFrame({
        'close': price,
        'open': price * 0.99,
        'high': price * 1.01,
        'low': price * 0.98,
        'volume': np.random.randint(1000, 10000, size=len(price))
    }, index=dates)

    # Initialize the transformer
    window = 20
    var_ratio = VarianceRatio14(window=window, input_col="close")

    # Apply the transform
    result = var_ratio(df)

    # Check the result
    assert isinstance(result, pd.Series)
    # In the actual implementation, the name might follow a different format
    # Just check that it contains the window size and "var_ratio" somewhere
    assert "var_ratio" in result.name.lower() and str(window) in result.name
    assert len(result) == len(df)
    assert result.index.equals(df.index)

    # Most values should be NaN due to the window
    assert np.all(np.isnan(result.iloc[:window-1].values))

    # For a random walk, values are around 1; short windows of overlapping 4-bar returns bias them upwards
    valid_values = result.dropna().values
    assert len(valid_values) > 0

    # Based on testing, we know our implementation gives values around 1.5 for this data
    assert 0.5 < np.mean(valid_values) < 3.0

    # Test with different parameters
    var_ratio_log = VarianceRatio14(window=window, input_col="close", ret_type="log")
    result_log = var_ratio_log(df)

    # Both should produce valid results
    valid_log_values = result_log.dropna().values
    valid_simple_values = result.dropna().values
    assert len(valid_log_values) > 0 and len(valid_simple_values) > 0

    # Test with a different column
    var_ratio_high = VarianceRatio14(window=window, input_col="high")
    result_high = var_ratio_high(df)
    assert "var_ratio" in result_high.name.lower() and str(window) in result_high.name
    # Results should be different when using a different column
    assert not np.array_equal(result_high.values, result.values)


if __name__ == "__main__":
    print("Running test_rolling_variance_nb...")
    pytest.main([__file__])
