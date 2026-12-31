import logging

import numpy as np
import pandas as pd
import pytest

from finmlkit.bar.data_model import TradesData
from finmlkit.label.kit import SampleWeights, TBMLabel
from finmlkit.label.tbm import triple_barrier
from finmlkit.label.weights import average_uniqueness

T0 = 1_700_000_000_000_000_000
SECOND = 10 ** 9
N = 200
TIMESTAMPS = T0 + np.arange(N) * SECOND
PRICES = 100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, .001, N)))
EVENT_IDXS = np.array([10, 50, 90])


def make_trades(timestamps, prices):
    n = len(prices)
    return TradesData(np.asarray(timestamps, dtype=np.int64), np.asarray(prices, dtype=np.float64), np.ones(n),
                      np.arange(n), side=np.ones(n, dtype=np.int8), timestamp_unit='ns')


def make_features(event_timestamps, target=.002):
    return pd.DataFrame({'sigma': target}, index=pd.to_datetime(event_timestamps))


def make_label(features, barriers=(1., 1.)):
    return TBMLabel(features, 'sigma', 0., barriers, pd.Timedelta(seconds=50))


def test_events_without_trades_in_vertical_window_are_dropped(caplog):
    timestamps = np.concatenate([T0 + np.arange(20) * SECOND, T0 + (1000 + np.arange(180)) * SECOND])
    event_idxs = np.array([5, 19, 100])

    _, touch_idxs, rets, _ = triple_barrier(timestamps, PRICES, event_idxs, np.full(3, .002), (1., 1.),
                                            50., 1., None, 0.)
    assert touch_idxs[1] == 19
    assert np.isnan(rets[1])

    label = make_label(make_features(timestamps[event_idxs]))
    features, out = label.compute_labels(make_trades(timestamps, PRICES))

    assert out.event_idx.tolist() == [5, 100]
    assert features.index.equals(out.index)
    assert label.event_count == 2
    assert (out.touch_time > out.index).all()
    assert any(r.levelno == logging.WARNING and 'Dropped 1 ' in r.getMessage() for r in caplog.records)


def test_event_maps_to_last_trade_of_same_timestamp_block():
    timestamps = [T0, T0 + SECOND] + [T0 + 2 * SECOND] * 5 + [T0 + (3 + i) * SECOND for i in range(60)]
    prices = [100, 100, 100, 100.5, 101, 101.5, 102] + [102] * 60
    _, out = make_label(make_features([T0 + 2 * SECOND], .005), (2., 2.)).compute_labels(
        make_trades(timestamps, prices))

    assert out.event_idx.tolist() == [6]
    assert out.returns.tolist() == [0.]


def test_event_between_trades_maps_to_next_trade():
    _, out = make_label(make_features([T0 + 10 * SECOND + 1])).compute_labels(make_trades(TIMESTAMPS, PRICES))

    assert out.event_idx.tolist() == [11]


@pytest.mark.parametrize("unit", ["s", "ms", "us"])
def test_index_resolution_does_not_change_labels(unit):
    trades = make_trades(TIMESTAMPS, PRICES)
    features = make_features(TIMESTAMPS[EVENT_IDXS])
    _, expected = make_label(features).compute_labels(trades)
    _, out = make_label(features.set_axis(features.index.as_unit(unit))).compute_labels(trades)

    assert out.event_idx.tolist() == EVENT_IDXS.tolist()
    pd.testing.assert_frame_equal(out.reset_index(drop=True), expected.reset_index(drop=True))


def touch_idxs_for(barriers):
    return triple_barrier(TIMESTAMPS, PRICES, EVENT_IDXS, np.full(3, .002), barriers, 50., 1., None, 0.)[1].tolist()


def test_negative_infinity_disables_horizontal_barriers():
    assert touch_idxs_for((-np.inf, 3.)) == touch_idxs_for((np.inf, 3.)) == [60, 100, 140]
    assert touch_idxs_for((3., -np.inf)) == touch_idxs_for((3., np.inf))
    assert touch_idxs_for((-np.inf, -np.inf)) == [60, 100, 140]


def label_one_event(seconds, prices, vertical_barrier, side=None):
    return [out[0] for out in triple_barrier(
        T0 + (np.array(seconds) * SECOND).astype(np.int64), np.array(prices, dtype=np.float64), np.array([0]),
        np.array([.01]), (1., 1.), vertical_barrier, 1., side, 0.)]


@pytest.mark.parametrize("first_price, last_price, label", [(99.2, 101.1, 1), (100.8, 98.9, -1)])
def test_barrier_hit_on_the_last_price_of_the_window_has_full_weight(first_price, last_price, label):
    # The path first moves towards the opposite barrier, which lowers the weight of a vertical touch
    prices = [100., first_price, last_price, last_price]
    last_in_window = label_one_event([0, 10, 20, 40], prices, 20.)
    inside_window = label_one_event([0, 10, 20, 25], prices, 30.)

    assert last_in_window == inside_window
    assert last_in_window == [label, 2, pytest.approx(np.log(last_price / 100.)), 1.]


@pytest.mark.parametrize("price, side, label, weight", [
    (95., None, -1, 1.),
    (105., None, 1, 1.),
    (99.5, None, -1, -np.log(.995) / .01),
    (95., np.array([-1], dtype=np.int8), 1, 1.),
    (95., np.array([1], dtype=np.int8), 0, 1.),
])
def test_window_without_trades_after_the_minimum_close_time(price, side, label, weight):
    # The only trade comes 0.5 s after the event, before the minimum close time of 1 s
    result = label_one_event([0, .5, 40], [100., price, 100.], 30., side)

    sign = 1 if side is None else side[0]
    assert result == [label, 1, pytest.approx(sign * np.log(price / 100.)), pytest.approx(weight)]


def test_undefined_vertical_touch_weights_are_neutral():
    index = pd.to_datetime(TIMESTAMPS[:3])
    uniqueness = pd.Series([1., .5, .8], index=index)
    out = SampleWeights.compute_final_weights(uniqueness, vertical_touch_weights=pd.Series([.5, np.nan, 1.], index=index))
    expected = SampleWeights.compute_final_weights(uniqueness, vertical_touch_weights=pd.Series([.5, 1., 1.], index=index))

    pd.testing.assert_frame_equal(out, expected)


def test_concurrency_above_int16_range():
    n_events = 40_000
    event_idxs = np.zeros(n_events, dtype=np.int64)
    weights, concurrency = average_uniqueness(TIMESTAMPS[:2], event_idxs, event_idxs + 1)

    assert concurrency.tolist() == [n_events, n_events]
    assert weights[0] == pytest.approx(1 / n_events)
