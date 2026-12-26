import numpy as np
import pytest

from finmlkit.feature.core.reversion import vwap_distance


def _reference(close, volume, n_periods, is_log):
    out = np.full(close.size, np.nan)
    for i in range(n_periods - 1, close.size):
        c = close[i - n_periods + 1:i + 1].astype(np.float64)
        v = volume[i - n_periods + 1:i + 1].astype(np.float64)
        if np.isnan(c).any() or np.isnan(v).any():
            continue
        if not v.any():
            out[i] = out[i - 1] if i >= n_periods else np.nan
            continue
        ratio = c[-1] / (np.sum(c * v) / np.sum(v))
        out[i] = np.log(ratio) if is_log else ratio - 1.0
    return out


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("is_log", [False, True])
def test_zero_volume_window_carries_previous_value(dtype, is_log):
    for seed in range(50):
        rng = np.random.default_rng(seed)
        volume = np.r_[rng.exponential(5, 100).round(3), np.zeros(20), rng.exponential(5, 20)].astype(dtype)
        close = 100 + np.cumsum(rng.normal(0, .1, 140)).round(2)
        np.testing.assert_allclose(
            vwap_distance(close, volume, 10, is_log), _reference(close, volume, 10, is_log), atol=1e-10)


@pytest.mark.parametrize("n_periods", [1, 5])
def test_zero_volume_first_window_is_nan(n_periods):
    volume = np.r_[np.zeros(6), np.ones(4)]
    close = np.arange(10.0, 20.0)
    np.testing.assert_allclose(
        vwap_distance(close, volume, n_periods, False), _reference(close, volume, n_periods, False), atol=1e-12)


@pytest.mark.parametrize("column", ["close", "volume"])
@pytest.mark.parametrize("nan_bar", [2, 30])
def test_nan_only_affects_windows_containing_it(column, nan_bar):
    rng = np.random.default_rng(7)
    data = {"close": 100 + np.cumsum(rng.normal(size=60)), "volume": rng.exponential(5, 60)}
    data["volume"][31:45] = 0.0
    data[column][nan_bar] = np.nan
    np.testing.assert_allclose(
        vwap_distance(data["close"], data["volume"], 10, False),
        _reference(data["close"], data["volume"], 10, False), atol=1e-10)
