import numpy as np
import pandas as pd
import pytest

from finmlkit.feature.transforms import (
    BiPowerVariation,
    CUSUMTest,
    DailyGap,
    DirRunLen,
    HurstExponent,
    StochK,
)


def _returns_frame(returns):
    index = pd.date_range("2024-01-01", periods=len(returns), freq="min")
    return pd.DataFrame({"ret1": returns}, index=index)


def _ramp(tz=None, freq="15min", days=4):
    index = pd.date_range("2024-01-01", periods=days * 96, freq=freq, tz=tz)
    return pd.DataFrame({"close": 100.0 + np.arange(len(index))}, index=index)


def test_stoch_k_matches_textbook_formula():
    rng = np.random.default_rng(0)
    n, length = 500, 14
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    open_ = np.r_[100, close[:-1]]
    df = pd.DataFrame(
        {
            "high": np.maximum(open_, close) * (1 + rng.uniform(0, 0.002, n)),
            "low": np.minimum(open_, close) * (1 - rng.uniform(0, 0.002, n)),
            "close": close,
        },
        index=pd.date_range("2024-01-01", periods=n, freq="min"),
    )
    lowest = df["low"].rolling(length).min()
    highest = df["high"].rolling(length).max()
    expected = 100 * (df["close"] - lowest) / (highest - lowest)

    result = StochK(length)(df)

    np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-9)
    assert result.dropna().between(0, 100).all()


@pytest.mark.parametrize("tz", [None, "UTC"])
def test_daily_gap_uses_last_bar_of_previous_day(tz):
    df = _ramp(tz)
    expected = pd.Series(np.nan, index=df.index, name="close_daily_gap")
    for row in (96, 192, 288):
        expected.iloc[row] = (100 + row) / (99 + row) - 1

    pd.testing.assert_series_equal(DailyGap()(df), expected, check_freq=False)


def test_daily_gap_midnight_is_utc_for_other_timezones():
    df = _ramp("UTC")
    result = DailyGap()(df.tz_convert("America/New_York"))
    np.testing.assert_array_equal(result, DailyGap()(df))
    assert result.notna().sum() == 3


@pytest.mark.parametrize("cut", [96, 97, 144, 193])
def test_daily_gap_does_not_depend_on_later_rows(cut):
    df = _ramp()
    altered = df.copy()
    altered.iloc[cut + 1:] = 500.0

    expected = DailyGap()(df).iloc[:cut + 1]
    assert expected.notna().any()
    np.testing.assert_array_equal(DailyGap()(altered).iloc[:cut + 1], expected)
    np.testing.assert_array_equal(DailyGap()(df.iloc[:cut + 1]), expected)


def test_daily_gap_is_nan_without_midnight_bar_or_previous_day():
    df = _ramp()
    missing_midnight = df.drop(df.index[96])
    missing_day = df.drop(df.index[96:192])

    assert DailyGap()(missing_midnight).loc["2024-01-02"].isna().all()
    assert DailyGap()(missing_day).loc["2024-01-03"].isna().all()


def test_daily_gap_unsorted_input_keeps_input_index():
    df = _ramp()
    shuffled = df.sample(frac=1, random_state=0)
    result = DailyGap()(shuffled)
    assert result.index.equals(shuffled.index)
    np.testing.assert_array_equal(result.sort_index(), DailyGap()(df))


def test_bipower_variation_estimates_integrated_variance():
    sigma, window = 0.01, 100
    returns = np.random.default_rng(1).normal(0, sigma, 50_000)
    bv = BiPowerVariation(window)(_returns_frame(returns))
    assert bv.mean() / (window * sigma ** 2) == pytest.approx(1.0, abs=0.02)


def test_dir_run_len_does_not_overflow_on_long_runs():
    returns = np.r_[np.nan, np.ones(300), -np.ones(300)]
    expected = np.r_[0, np.arange(1, 301), np.arange(1, 301)]
    np.testing.assert_array_equal(DirRunLen()(_returns_frame(returns)), expected)


def test_dir_run_len_nan_return_resets_run():
    returns = [np.nan, 1.0, 1.0, np.nan, 1.0, 1.0, np.nan, np.nan, -1.0]
    result = DirRunLen()(_returns_frame(returns))
    np.testing.assert_array_equal(result, [0, 1, 2, 0, 1, 2, 0, 0, 1])


def test_cusum_age_counts_to_max_age_above_255():
    n, max_age = 600, 288
    close = 100 + 0.1 * (np.arange(n) % 2)
    df = pd.DataFrame({"close": close}, index=pd.date_range("2024-01-01", periods=n, freq="min"))

    _, _, flag_up, flag_down, age_up, age_down = CUSUMTest(max_age=max_age)(df)

    assert not flag_up.any() and not flag_down.any()
    expected = np.minimum(np.arange(n), max_age)
    np.testing.assert_array_equal(age_up, expected)
    np.testing.assert_array_equal(age_down, expected)


def test_hurst_rejects_window_not_longer_than_largest_lag():
    with pytest.raises(ValueError, match="window"):
        HurstExponent(window=8)
