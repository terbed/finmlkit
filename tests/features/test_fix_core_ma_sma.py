import math
import numpy as np
import pandas as pd
import pytest

from finmlkit.feature.core.ma import ewma, sma


def _reference_sma(array: np.ndarray, window: int) -> np.ndarray:
    n = len(array)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or window > n:
        return out
    for i in range(window - 1, n):
        out[i] = math.fsum(array[i - window + 1:i + 1]) / window
    return out


@pytest.mark.parametrize("window", [1, 2, 3, 14, 20, 100, 500])
def test_sma_matches_reference_and_pandas(window):
    rng = np.random.default_rng(100 + window)
    n = 600
    arr = rng.normal(100.0, 2.5, size=n)

    got = sma(arr, window)
    ref = _reference_sma(arr, window)
    pd_ref = pd.Series(arr).rolling(window).mean().to_numpy()

    np.testing.assert_array_equal(np.isnan(got), np.isnan(ref))
    valid = ~np.isnan(ref)
    np.testing.assert_allclose(got[valid], ref[valid], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(
        got[valid], pd_ref[valid], atol=1e-12, rtol=1e-12
    )


def test_sma_nan_handling_and_recovery():
    rng = np.random.default_rng(7)
    n = 200
    arr = rng.normal(50.0, 1.0, size=n)

    # Leading, middle, consecutive, trailing, and all-NaN cases
    arr_nan = arr.copy()
    arr_nan[0:4] = np.nan
    arr_nan[30] = np.nan
    arr_nan[60:70] = np.nan
    arr_nan[195:] = np.nan

    for window in (1, 2, 5, 16, 40):
        got = sma(arr_nan, window)
        ref = _reference_sma(arr_nan, window)
        np.testing.assert_array_equal(np.isnan(got), np.isnan(ref))
        valid = ~np.isnan(ref)
        np.testing.assert_allclose(
            got[valid], ref[valid], atol=1e-12, rtol=1e-12
        )

    # Simultaneous NaN leaving and NaN entering keeps nan_count balanced
    arr_both = np.array(
        [np.nan, 1.0, 2.0, 3.0, np.nan, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
        dtype=np.float64,
    )
    got_both = sma(arr_both, 4)
    ref_both = _reference_sma(arr_both, 4)
    np.testing.assert_array_equal(np.isnan(got_both), np.isnan(ref_both))
    valid_both = ~np.isnan(ref_both)
    np.testing.assert_allclose(
        got_both[valid_both], ref_both[valid_both], atol=1e-13, rtol=1e-13
    )

    # All-NaN input
    got_all_nan = sma(np.full(32, np.nan), 5)
    assert np.all(np.isnan(got_all_nan))


def test_sma_large_offset_and_spike_exit_and_long_refresh():
    rng = np.random.default_rng(42)
    # Large offset stream long enough (>16384) to trigger periodic refresh
    n = 18000
    arr_off = 1e9 + rng.normal(0.0, 1.0, size=n)
    got_off = sma(arr_off, 100)
    for idx in range(99, n, 503):
        exact = math.fsum(arr_off[idx - 99:idx + 1]) / 100.0
        assert math.isclose(got_off[idx], exact, rel_tol=1e-13)

    # Spike exit and +/- cancellation inside a 16-element block
    arr_sp = np.array(
        [1.0, 2.0, 1e16, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, -1e16,
         1.0, 2.0, 1e16, 3.0, 4.0, 5.0, 6.0, 7.0],
        dtype=np.float64,
    )
    got_sp = sma(arr_sp, 3)
    ref_sp = _reference_sma(arr_sp, 3)
    np.testing.assert_allclose(got_sp[2:], ref_sp[2:], atol=1e-13, rtol=1e-13)

    # Constant zeros (stays O(N), no spurious refresh)
    got_zero = sma(np.zeros(500, dtype=np.float64), 20)
    np.testing.assert_array_equal(got_zero[19:], np.zeros(481))


def test_sma_inf_and_integer_and_boundary_inputs():
    # Infinity sliding in and back out recovers cleanly
    arr_inf = np.array(
        [1.0, 2.0, np.inf, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        dtype=np.float64,
    )
    got_inf = sma(arr_inf, 3)
    assert (
        np.isinf(got_inf[2])
        and np.isinf(got_inf[3])
        and np.isinf(got_inf[4])
    )
    np.testing.assert_allclose(got_inf[5:], [5.0, 6.0, 7.0, 8.0, 9.0])

    # Integer array input
    ints = np.arange(1, 21, dtype=np.int64)
    got_int = sma(ints, 4)
    expected_int = pd.Series(ints).rolling(4).mean().to_numpy()
    np.testing.assert_allclose(got_int, expected_int)

    # Empty array, short array (window > n), window == n
    assert len(sma(np.array([], dtype=np.float64), 5)) == 0
    short = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    assert np.all(np.isnan(sma(short, 5)))
    np.testing.assert_allclose(sma(short, 3), [np.nan, np.nan, 2.0])

    # Invalid window <= 0 and invalid ewma span < 1
    for bad_w in (0, -1, -10):
        with pytest.raises(ValueError, match="window must be greater than 0"):
            sma(short, bad_w)
    with pytest.raises(ValueError, match="span size"):
        ewma(short, 0)
