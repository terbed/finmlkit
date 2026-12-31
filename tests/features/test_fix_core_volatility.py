import numpy as np
import pandas as pd
import pytest

from finmlkit.feature.core.utils import comp_zscore
from finmlkit.feature.core.volatility import atr, bollinger_percent_b, ewmst, ewmst_mean0, true_range


def _ewmst_reference(timestamps, y, half_life):
    out = np.full(len(y), np.nan)
    alpha = np.zeros(len(y))
    alpha[1:] = 1.0 - 0.5 ** (np.diff(timestamps) / 1e9 / half_life)
    for i in range(1, len(y)):
        weights = alpha[:i + 1] * 0.5 ** ((timestamps[i] - timestamps[:i + 1]) / 1e9 / half_life)
        valid = ~np.isnan(y[:i + 1])
        weights, values = weights[valid], y[:i + 1][valid]
        if len(values) < 2:
            continue
        total = weights.sum()
        mean = (weights * values).sum() / total
        out[i] = np.sqrt((weights * (values - mean) ** 2).sum() / (total - (weights ** 2).sum() / total))
    return out


def test_ewmst_nan_carries_no_weight():
    y = np.random.default_rng(1).normal(0, 0.01, 200)
    y[:60] = np.nan
    y[[100, 101, 150]] = np.nan
    timestamps = np.arange(200, dtype=np.int64) * 60 * 10 ** 9

    result = ewmst(timestamps, y, 3600.0)

    assert np.isnan(result[:61]).all()
    np.testing.assert_allclose(result, _ewmst_reference(timestamps, y, 3600.0), rtol=1e-6)


def test_half_life_matches_pandas():
    y = pd.Series(np.random.default_rng(1).normal(0, 0.01, 200))
    y[[0, 40, 41]] = np.nan
    timestamps = np.arange(200, dtype=np.int64) * 60 * 10 ** 9

    std = ewmst(timestamps, y.values, 600.0)
    std_mean0 = ewmst_mean0(timestamps, y.values, 600.0)

    np.testing.assert_allclose(std, y.ewm(halflife=10).std(), rtol=1e-6)
    np.testing.assert_allclose(std_mean0, np.sqrt((y ** 2).ewm(halflife=10).mean()), rtol=1e-6)


def test_ewmst_undefined_until_second_observation():
    y = np.array([np.nan, 0.01, np.nan, np.nan, 0.02, 0.01])
    timestamps = np.arange(6, dtype=np.int64) * 10 ** 9
    result = ewmst(timestamps, y, 5.0)
    np.testing.assert_array_equal(np.isnan(result), [True, True, True, True, False, False])


def test_ewmst_floors_zero_variance():
    timestamps = np.arange(10, dtype=np.int64) * 10 ** 9
    result = ewmst(timestamps, np.zeros(10), 5.0, 1e-6)
    np.testing.assert_array_equal(result[2:], 1e-6)


@pytest.mark.parametrize("nan_idx", [[3], [25], [0, 30, 31, 45]])
def test_bollinger_recovers_after_nan(nan_idx):
    close = 100.0 + np.cumsum(np.random.default_rng(2).normal(size=80))
    close[nan_idx] = np.nan
    rolling = pd.Series(close).rolling(10)
    expected = (close - (rolling.mean() - 2 * rolling.std())) / (4 * rolling.std())
    np.testing.assert_allclose(bollinger_percent_b(close, 10, 2.0), expected, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("step", [1.0, 0.1, 0.01])
def test_bollinger_small_moves_at_a_high_price(step):
    moves = np.cumsum(np.random.default_rng(4).choice([-1.0, 1.0], 2000))
    # Shifting and scaling the price does not change %B
    expected = bollinger_percent_b(moves, 20, 2.0)
    np.testing.assert_allclose(bollinger_percent_b(100_000 + step * moves, 20, 2.0), expected, atol=1e-6)


@pytest.mark.parametrize("price", [0.1, 60_010.37, 100_000.1])
def test_bollinger_is_undefined_on_a_flat_window(price):
    volatile = price * np.exp(np.cumsum(np.random.default_rng(5).normal(0, 1e-3, 200)))
    result = bollinger_percent_b(np.r_[volatile, np.full(60, price)], 20, 2.0)
    assert np.isfinite(result[19:200]).all()
    assert np.isnan(result[-41:]).all()


@pytest.mark.parametrize("num_std", [0.0, -2.0])
def test_bollinger_is_undefined_without_a_positive_band_width(num_std):
    close = 100.0 + np.cumsum(np.random.default_rng(6).normal(size=50))
    assert np.isnan(bollinger_percent_b(close, 10, num_std)).all()


def _ohlc(n, seed):
    rng = np.random.default_rng(seed)
    close = 100.0 + np.cumsum(rng.normal(size=n))
    return close + rng.uniform(0.1, 1.0, n), close - rng.uniform(0.1, 1.0, n), close


def test_atr_ema_restarts_after_nan():
    window, nan_bar = 5, 20
    high, low, close = _ohlc(60, 3)
    clean = atr(high, low, close, window, True)
    for column in (high, low, close):
        column[nan_bar] = np.nan
    result = atr(high, low, close, window, True)

    tr = true_range(high, low, close)
    seed = nan_bar + 1 + window
    expected = np.full(60, np.nan)
    expected[:nan_bar] = clean[:nan_bar]
    expected[seed] = tr[nan_bar + 2:seed + 1].mean()
    for i in range(seed + 1, 60):
        expected[i] = ((window - 1) * expected[i - 1] + tr[i]) / window
    np.testing.assert_allclose(result, expected)


def test_atr_ema_starts_after_all_nan_first_window():
    high, low, close = _ohlc(30, 4)
    for column in (high, low, close):
        column[:8] = np.nan
    result = atr(high, low, close, 5, True)
    assert np.isnan(result[:13]).all()
    assert np.isfinite(result[13:]).all()
    assert result[13] == pytest.approx(true_range(high, low, close)[9:14].mean())


def test_atr_normalize_is_nan_without_mid_price():
    high, low, close = _ohlc(12, 5)
    high[7] = np.nan
    raw = atr(high, low, close, 4, False, False)
    result = atr(high, low, close, 4, False, True)
    np.testing.assert_allclose(result, raw / ((high + low) / 2.0))


@pytest.mark.parametrize("value,window,ddof", [(0.1, 7, 1), (1234.56, 20, 1), (50000.1, 500, 0)])
def test_zscore_flat_window_is_nan(value, window, ddof):
    assert np.isnan(comp_zscore(np.full(window + 10, value), window, ddof)).all()


def test_zscore_keeps_small_genuine_variation():
    x = 50000.0 + 1e-6 * np.random.default_rng(6).normal(size=40)
    assert np.isfinite(comp_zscore(x, 20, 1)[19:]).all()
