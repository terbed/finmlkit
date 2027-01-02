import numpy as np
import pandas as pd
import pytest

from finmlkit.feature.core.correlation import rolling_price_volume_correlation


def _reference_rolling_pv_corr(
    price: np.ndarray, volume: np.ndarray, window: int
) -> np.ndarray:
    """Two-pass naive reference implementation matching exact definition."""
    n = len(price)
    result = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or window < 2 or window >= n:
        return result

    returns = np.full(n, np.nan, dtype=np.float64)
    for i in range(1, n):
        if (
            not np.isnan(price[i])
            and not np.isnan(price[i - 1])
            and price[i - 1] != 0.0
        ):
            returns[i] = (price[i] - price[i - 1]) / price[i - 1]

    for i in range(window, n):
        if np.isnan(returns[i]) or np.isnan(volume[i]):
            continue
        xr = []
        xv = []
        for j in range(i - window + 1, i + 1):
            if not np.isnan(returns[j]) and not np.isnan(volume[j]):
                xr.append(returns[j])
                xv.append(volume[j])
        m = len(xr)
        if m < 2:
            continue
        mx = sum(xr) / m
        my = sum(xv) / m
        cov = 0.0
        sx = 0.0
        sy = 0.0
        for k in range(m):
            dx = xr[k] - mx
            dy = xv[k] - my
            cov += dx * dy
            sx += dx * dx
            sy += dy * dy
        if sx > 0.0 and sy > 0.0:
            corr = cov / (np.sqrt(sx) * np.sqrt(sy))
            result[i] = max(-1.0, min(1.0, corr))
    return result


def test_rolling_pv_corr_matches_reference_across_windows():
    rng = np.random.default_rng(7)
    n = 600
    price = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=n)))
    volume = rng.lognormal(mean=8.0, sigma=0.6, size=n)

    for window in (2, 3, 4, 15, 20, 100, 500, 600):
        got = rolling_price_volume_correlation(price, volume, window)
        ref = _reference_rolling_pv_corr(price, volume, window)
        np.testing.assert_array_equal(np.isnan(got), np.isnan(ref))
        valid = ~np.isnan(ref)
        if np.any(valid):
            np.testing.assert_allclose(
                got[valid], ref[valid], atol=1e-12, rtol=1e-12
            )


def test_rolling_pv_corr_window2_signs_and_constant():
    # Exact dyadic returns: [nan, +0.5, +1.0, -0.5, +1.0, +0.5, 0, +1, -0.5]
    price = np.array(
        [100.0, 150.0, 300.0, 150.0, 300.0, 450.0, 450.0, 900.0, 450.0],
        dtype=np.float64,
    )
    volume = np.array(
        [10.0, 20.0, 30.0, 40.0, 40.0, 20.0, 10.0, 50.0, 10.0],
        dtype=np.float64,
    )
    got = rolling_price_volume_correlation(price, volume, 2)
    assert np.isnan(got[0]) and np.isnan(got[1])
    assert got[2] == 1.0   # dr>0, dv>0
    assert got[3] == -1.0  # dr<0, dv>0
    assert np.isnan(got[4])  # dv==0
    assert got[5] == 1.0   # dr<0 (+1.0 -> +0.5), dv<0
    assert got[6] == 1.0   # dr<0 (+0.5 -> 0.0), dv<0
    assert got[7] == 1.0   # dr>0 (0.0 -> +1.0), dv>0
    assert got[8] == 1.0   # dr<0 (+1.0 -> -0.5), dv<0


def test_rolling_pv_corr_nans_and_recovery():
    rng = np.random.default_rng(11)
    n = 1300
    price = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=n)))
    volume = rng.lognormal(mean=8.0, sigma=0.6, size=n)
    price[[5, 25, 26, 80, 150, 700, 1100]] = np.nan
    volume[[10, 40, 41, 42, 43, 44, 45, 120, 220, 1050]] = np.nan
    price[200:215] = np.nan
    volume[250:255] = 5.0
    # Sparse valid points > window apart so elif curr_valid hits refresh
    volume[1100:1220] = np.nan
    volume[1100:1220:5] = 500.0

    for window in (2, 3, 10, 30):
        got = rolling_price_volume_correlation(price, volume, window)
        ref = _reference_rolling_pv_corr(price, volume, window)
        np.testing.assert_array_equal(np.isnan(got), np.isnan(ref))
        valid = ~np.isnan(ref)
        np.testing.assert_allclose(
            got[valid], ref[valid], atol=1e-11, rtol=1e-11
        )


def test_rolling_pv_corr_constant_segments_and_zero_variance():
    rng = np.random.default_rng(19)
    n = 200
    price = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=n)))

    for cval in (5.0, 100.0, 0.1):
        got = rolling_price_volume_correlation(
            price[:80], np.full(80, cval), 10
        )
        assert np.all(np.isnan(got))

    v_trans = np.concatenate(
        [rng.lognormal(8.0, 0.6, size=80), np.full(120, 0.1)]
    )
    for window in (3, 10, 40):
        got = rolling_price_volume_correlation(price, v_trans, window)
        assert np.all(np.isnan(got[80 + window:]))

    p_nan = price.copy()
    p_nan[85:90] = np.nan
    got_nan = rolling_price_volume_correlation(p_nan, v_trans, 10)
    assert np.all(np.isnan(got_nan[95:]))

    price_flat = np.concatenate([[10.0, 11.0], np.full(60, 11.0)])
    got_flat = rolling_price_volume_correlation(
        price_flat, rng.uniform(10.0, 100.0, size=62), 5
    )
    assert np.all(np.isnan(got_flat[7:]))


def test_rolling_pv_corr_large_offset_and_volatility_collapse():
    rng = np.random.default_rng(31)
    n = 300
    price = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=n)))
    volume_offset = 1e12 + rng.normal(0.0, 5.0, size=n)
    got_off = rolling_price_volume_correlation(price, volume_offset, 20)
    pd_off = (
        pd.Series(price)
        .pct_change()
        .rolling(20)
        .corr(pd.Series(volume_offset))
        .to_numpy()
    )
    valid = ~np.isnan(got_off) & ~np.isnan(pd_off)
    np.testing.assert_allclose(got_off[valid], pd_off[valid], atol=1e-3)

    volume_1e9 = 1e9 + rng.normal(0.0, 5.0, size=120)
    got_1e9 = rolling_price_volume_correlation(price[:120], volume_1e9, 20)
    rets = np.diff(price[:120]) / price[:119]
    for i in range(20, 120):
        x = rets[i - 20:i]
        y = volume_1e9[i - 19:i + 1] - 1e9
        expected = np.corrcoef(x, y)[0, 1]
        assert abs(got_1e9[i] - expected) < 1e-12

    v_spike = rng.lognormal(8.0, 0.6, size=n)
    v_spike[50] = 1e12
    v_spike[150:155] = 1e10
    p_spike = price.copy()
    p_spike[100] = p_spike[99] * 1e6
    for window in (2, 3, 10, 50):
        got_sp = rolling_price_volume_correlation(p_spike, v_spike, window)
        ref_sp = _reference_rolling_pv_corr(p_spike, v_spike, window)
        np.testing.assert_array_equal(np.isnan(got_sp), np.isnan(ref_sp))
        v_mask = ~np.isnan(ref_sp)
        np.testing.assert_allclose(
            got_sp[v_mask], ref_sp[v_mask], atol=1e-10, rtol=1e-10
        )


def test_rolling_pv_corr_zero_prices_and_long_refresh():
    rng = np.random.default_rng(41)
    n = 1300
    price = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=n)))
    volume = rng.lognormal(8.0, 0.6, size=n)
    price[1] = 0.0
    price[2] = np.nan
    volume[3] = np.nan
    price[10] = 0.0
    price[500] = 0.0

    got = rolling_price_volume_correlation(price, volume, 10)
    ref = _reference_rolling_pv_corr(price, volume, 10)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(ref))
    valid = ~np.isnan(ref)
    np.testing.assert_allclose(got[valid], ref[valid], atol=1e-12, rtol=1e-12)


def test_rolling_pv_corr_boundary_inputs():
    for w in (-1, 0, 1, 2):
        out = rolling_price_volume_correlation(
            np.array([], dtype=np.float64), np.array([], dtype=np.float64), w
        )
        assert len(out) == 0

    p = np.array([10.0, 11.0, 12.0, 13.0], dtype=np.float64)
    v = np.array([100.0, 110.0, 120.0, 130.0], dtype=np.float64)
    for w in (-5, 0, 1, 4, 5):
        out = rolling_price_volume_correlation(p, v, w)
        assert out.shape == (4,)
        assert np.all(np.isnan(out))

    with pytest.raises(ValueError, match="same length"):
        rolling_price_volume_correlation(p, v[:3], 2)
