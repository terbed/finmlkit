import numpy as np
import pandas as pd
import pytest

from finmlkit.bar.base import comp_bar_directional_features
from finmlkit.bar.data_model import TradesData
from finmlkit.bar.kit import TickBarKit, TimeBarKit
from finmlkit.bar.utils import comp_price_tick_size, merge_split_trades

T0 = 1_700_000_000_000_000_000
SECOND = 10 ** 9
CUMULATIVE_COLUMNS = ['cum_ticks_min', 'cum_ticks_max', 'cum_volume_min', 'cum_volume_max',
                      'cum_dollars_min', 'cum_dollars_max']


def make_trades(timestamps, prices, sides):
    n = len(prices)
    return TradesData(np.asarray(timestamps, dtype=np.int64), np.asarray(prices, dtype=np.float64), np.ones(n),
                      np.arange(n), side=np.asarray(sides, dtype=np.int8), timestamp_unit='ns')


def test_first_bar_spread_does_not_use_last_trade_of_dataset():
    out = comp_bar_directional_features(np.array([100., 100., 150., 150.]), np.ones(4), np.array([-1, 1, 3]),
                                        np.array([1, 1, -1, -1], dtype=np.int8))
    mean_spread, max_spread = out[6], out[7]

    assert mean_spread.tolist() == [0., 25.]
    assert max_spread.tolist() == [0., 50.]


def test_first_bar_with_single_trade_has_no_spread():
    out = comp_bar_directional_features(np.array([100., 150.]), np.ones(2), np.array([-1, 0, 1]),
                                        np.array([1, -1], dtype=np.int8))

    assert out[7].tolist() == [0., 50.]


def test_single_trade_bar_compares_with_the_previous_trade_side():
    # One trade per bar after the first trade: only the last trade flips side
    out = comp_bar_directional_features(np.array([100., 101., 102.]), np.ones(3), np.array([0, 1, 2]),
                                        np.array([1, 1, -1], dtype=np.int8))

    assert out[6].tolist() == [0., 1.]  # mean_spread
    assert out[7].tolist() == [0., 1.]  # max_spread


def test_empty_time_bars_report_zero_directional_features():
    half = SECOND // 2
    trades = make_trades([T0 + half, T0 + half + 1000, T0 + 3 * SECOND + half, T0 + 3 * SECOND + half + 1000],
                         [100., 100., 150., 150.], [1, 1, -1, -1])
    features = TimeBarKit(trades, pd.Timedelta(seconds=1)).build_directional_features()
    empty = features[features.ticks_buy + features.ticks_sell == 0]

    assert len(empty) >= 2
    assert (empty == 0).all().all()


def test_bar_with_only_unclassified_trades_reports_zero():
    out = comp_bar_directional_features(np.array([100., 101.]), np.ones(2), np.array([-1, 1]),
                                        np.zeros(2, dtype=np.int8))

    assert [values[0] for values in out] == [0] * 14


def test_cumulative_extremes_are_not_clamped():
    prices = np.array([1e5, 1e5, 1e5])
    bars = np.array([0, 2])
    buys = comp_bar_directional_features(prices, np.array([1., 2e4, 3e4]), bars, np.array([1, 1, 1], dtype=np.int8))
    sells = comp_bar_directional_features(prices, np.array([1., 2e9, 3e9]), bars, np.array([1, -1, -1], dtype=np.int8))

    assert buys[12][0] == pytest.approx(2e9)
    assert buys[13][0] == pytest.approx(5e9)
    assert sells[10][0] == pytest.approx(-5e9)
    assert sells[11][0] == pytest.approx(-2e9)


@pytest.mark.parametrize("tick, base", [
    (0.25, 5000), (0.125, 100), (0.025, 100), (0.0025, 1),
    (0.01, 60000), (0.05, 100), (0.5, 5000), (1, 30000), (5, 30000), (1e-8, 8e-6),
])
def test_tick_size_with_several_significant_digits(tick, base):
    steps = np.random.default_rng(0).integers(-40, 40, 5000)
    prices = np.round(base / tick + steps) * tick

    assert comp_price_tick_size(prices) == pytest.approx(tick, rel=1e-9)


def test_tick_size_tolerates_float32_prices():
    prices = (100 + 0.01 * np.arange(50)).astype(np.float32).astype(np.float64)

    assert comp_price_tick_size(prices) >= 0.001


def test_footprint_requires_explicit_tick_size_for_constant_prices():
    kit = TickBarKit(make_trades(T0 + np.arange(10) * SECOND, np.full(10, 5.), np.ones(10)), 5)

    with pytest.raises(ValueError, match="price_tick_size"):
        kit.build_footprints()
    assert kit.build_footprints(price_tick_size=0.01).price_tick == 0.01


def test_merge_split_trades_keeps_distinct_low_price_levels():
    prices = np.array([8.12e-6, 8.13e-6, 8.14e-6, 8.15e-6])
    _, merged_prices, amounts, _ = merge_split_trades(np.full(4, T0), prices, np.ones(4, dtype=np.float32),
                                                      np.zeros(4, dtype=np.bool_))

    assert merged_prices.tolist() == prices.tolist()
    assert amounts.tolist() == [1.] * 4
