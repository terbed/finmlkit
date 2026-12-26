import numpy as np
import pandas as pd
import pytest

from finmlkit.bar.data_model import TradesData


def test_int32_seconds_do_not_wrap():
    ts = np.array([1609459200, 1609459201], dtype=np.int32)
    td = TradesData(ts, np.array([1.0, 2.0]), np.ones(2), np.arange(2), timestamp_unit='s', preprocess=True)
    assert td.data.index.tolist() == [pd.Timestamp('2021-01-01 00:00:00'), pd.Timestamp('2021-01-01 00:00:01')]
    assert td.data['timestamp'].dtype == np.int64


def test_float_timestamps_raise_clear_error():
    ts = np.array([1609459200.5, 1609459201.5])
    with pytest.raises(TypeError, match="integer.*float64"):
        TradesData(ts, np.ones(2), np.ones(2), np.arange(2), timestamp_unit='s', preprocess=True)


def test_explicit_side_survives_merging():
    ts = np.array([1, 2, 3, 4]) + 1609459200000
    side = np.array([-1, -1, 1, -1], dtype=np.int8)
    td = TradesData(ts, np.array([10.0, 11, 12, 13]), np.ones(4), np.arange(4), side=side,
                    timestamp_unit='ms', preprocess=True)
    assert td.data['side'].tolist() == [-1, -1, 1, -1]


def test_explicit_opposite_sides_are_not_merged():
    ts = np.full(4, 1609459200000)
    side = np.array([1, 1, -1, -1], dtype=np.int8)
    td = TradesData(ts, np.full(4, 10.0), np.array([1.0, 2, 3, 4]), np.arange(4), side=side,
                    timestamp_unit='ms', preprocess=True)
    assert td.data['side'].tolist() == [1, -1]
    assert td.data['amount'].tolist() == [3.0, 7.0]
