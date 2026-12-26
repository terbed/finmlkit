import numpy as np
import pandas as pd
from numba.typed import List

from finmlkit.feature.core.volume import comp_flow_acceleration, volume_profile_developing


def test_volume_profile_developing_with_offset_start():
    rng = np.random.default_rng(0)
    n, start, tick = 40, 25, 0.5
    ts = np.arange(n, dtype=np.int64) * 60 * 10 ** 9
    levels, buys, sells = List(), List(), List()
    for _ in range(n):
        first = rng.integers(2000, 2010)
        levels.append(np.arange(first, first + 5, dtype=np.int32))
        buys.append(rng.exponential(1, 5).astype(np.float32))
        sells.append(rng.exponential(1, 5).astype(np.float32))
    highs = np.array([p[-1] * tick for p in levels])
    lows = np.array([p[0] * tick for p in levels])

    out_ts, poc, hva, lva = volume_profile_developing(
        ts, highs, lows, levels, buys, sells, ts[start], ts[-1], None, tick)

    totals = np.zeros(2100)
    expected_poc = []
    for t in range(start, n):
        totals[levels[t]] += buys[t] + sells[t]
        expected_poc.append(totals.argmax())
    np.testing.assert_array_equal(out_ts, ts[start:])
    np.testing.assert_array_equal(poc, expected_poc)
    assert ((lva <= poc) & (poc <= hva) & (lva > 0)).all()


def test_flow_acceleration_recovers_after_nan():
    volume = np.random.default_rng(1).exponential(10, 60)
    volume[[5, 30]] = np.nan
    series = pd.Series(volume)
    expected = np.log(series.rolling(3).sum() / series.shift(3).rolling(7).sum())
    np.testing.assert_allclose(comp_flow_acceleration(volume, 10, 3), expected, rtol=1e-8, atol=1e-10)
