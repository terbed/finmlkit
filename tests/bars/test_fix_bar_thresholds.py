import numpy as np

from finmlkit.bar.logic import _dollar_bar_indexer, _tick_bar_indexer, _volume_bar_indexer


def _per_bar(values, close_indices):
    """Sum values over each bar; a bar holds the trades after the previous close up to its own close."""
    return [float(values[close_indices[k] + 1:close_indices[k + 1] + 1].sum()) for k in range(len(close_indices) - 1)]


def test_dollar_bar_does_not_carry_the_closing_trade_into_the_next_bar():
    prices = np.ones(13)
    volumes = np.array([1., 1000., 1800.] + [100.] * 10)

    close = list(_dollar_bar_indexer(prices, volumes, 1000.))

    assert close == [0, 1, 2, 12]
    assert _per_bar(prices * volumes, close) == [1000., 1800., 1000.]


def test_large_trade_does_not_leave_one_trade_dollar_bars_behind():
    prices = np.ones(8)
    volumes = np.array([1., 5000.] + [10.] * 6)

    close = list(_dollar_bar_indexer(prices, volumes, 1000.))

    assert close == [0, 1]


def test_first_bar_does_not_count_the_opening_trade():
    n = 10
    assert list(_tick_bar_indexer(np.arange(n, dtype=np.int64), 3)) == [0, 3, 6, 9]
    assert list(_volume_bar_indexer(np.ones(n), 3.)) == [0, 3, 6, 9]
    assert list(_dollar_bar_indexer(np.full(n, 2.), np.ones(n), 6.)) == [0, 3, 6, 9]
