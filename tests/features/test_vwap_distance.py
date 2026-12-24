import numpy as np

from finmlkit.feature.core.reversion import vwap_distance


def _rolling_vwap(close, volume, n_periods):
    vwap = np.full(close.size, np.nan)
    for i in range(n_periods - 1, close.size):
        window = slice(i - n_periods + 1, i + 1)
        vwap[i] = np.sum(close[window] * volume[window]) / np.sum(volume[window])
    return vwap


def test_vwap_distance_simple():
    close = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
    volume = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

    result = vwap_distance(close, volume, 3, False)
    expected = close / _rolling_vwap(close, volume, 3) - 1.0

    assert np.isnan(result[:2]).all()
    np.testing.assert_allclose(result[2:], expected[2:])


def test_vwap_distance_log_first_window():
    """The first value must be a log distance too when is_log is set."""
    close = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
    volume = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

    result = vwap_distance(close, volume, 3, True)
    expected = np.log(close / _rolling_vwap(close, volume, 3))

    assert np.isnan(result[:2]).all()
    np.testing.assert_allclose(result[2:], expected[2:])


def test_vwap_distance_log_matches_simple():
    rng = np.random.default_rng(0)
    close = 100.0 + np.cumsum(rng.normal(size=50))
    volume = rng.uniform(1.0, 10.0, size=50)

    simple = vwap_distance(close, volume, 5, False)
    log = vwap_distance(close, volume, 5, True)

    np.testing.assert_allclose(log[4:], np.log1p(simple[4:]))
