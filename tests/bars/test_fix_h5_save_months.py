import logging

import numpy as np
import pandas as pd

from finmlkit.bar.data_model import TradesData
from finmlkit.bar.io import H5Inspector


def _hourly(start, n, ids=None, price=100.0):
    ts = pd.date_range(start, periods=n, freq='h').as_unit('ns').asi8
    ids = np.arange(n) if ids is None else ids
    return TradesData(ts, np.full(n, price), np.ones(n), ids, timestamp_unit='ns', preprocess=True)


def test_multi_month_save_writes_one_key_per_month(tmp_path):
    path = str(tmp_path / 't.h5')
    keys = _hourly('2021-01-30', 120).save_h5(path)
    assert keys == ['/trades/2021-01', '/trades/2021-02']

    inspector = H5Inspector(path)
    january, february = (inspector.get_metadata(key) for key in keys)
    assert (january['record_count'], february['record_count']) == (48, 72)
    assert january['last_timestamp'] == pd.Timestamp('2021-01-31 23:00').value
    assert february['first_timestamp'] == pd.Timestamp('2021-02-01').value

    assert _hourly('2021-02-01', 72, price=200.0).save_h5(path) == '/trades/2021-02'
    loaded = TradesData.load_trades_h5(path, start_time='2021-01-30', end_time='2021-03-01').data
    assert len(loaded) == 120
    assert not loaded.index.duplicated().any()
    assert loaded['price'].groupby(loaded.index.month).unique().map(list).to_dict() == {1: [100.0], 2: [200.0]}


def test_multi_month_save_can_append(tmp_path):
    path = str(tmp_path / 't.h5')
    _hourly('2021-02-10', 5).save_h5(path)
    _hourly('2021-01-31', 48).save_h5(path, overwrite_month=False)
    february = H5Inspector(path).get_metadata('/trades/2021-02')
    assert february['record_count'] == 29
    assert february['first_timestamp'] == pd.Timestamp('2021-02-01').value
    assert february['last_timestamp'] == pd.Timestamp('2021-02-10 04:00').value


def test_integrity_metadata_is_kept_per_month(tmp_path):
    path = str(tmp_path / 't.h5')
    ids = np.arange(120)
    ids[10:] += 12
    _hourly('2021-01-30', 120, ids).save_h5(path)

    inspector = H5Inspector(path)
    january, february = (inspector.get_metadata(f'/trades/2021-0{m}') for m in (1, 2))
    assert not january['data_integrity_ok'] and february['data_integrity_ok']
    assert january['missing_pct'] == 12 / 48 * 100
    assert february['missing_pct'] == 0
    assert inspector.get_integrity_info('/trades/2021-01')['missing_ids'].tolist() == [12]
    assert inspector.get_integrity_info('/trades/2021-02') is None


def test_explicit_month_key_stores_everything_under_it(tmp_path):
    path = str(tmp_path / 't.h5')
    assert _hourly('2021-01-30', 120).save_h5(path, month_key='2021-01') == '/trades/2021-01'
    assert H5Inspector(path).get_metadata('/trades/2021-01')['record_count'] == 120


def test_overwriting_a_month_warns_and_stores_the_new_rows(tmp_path, caplog):
    path = str(tmp_path / 't.h5')
    with caplog.at_level(logging.WARNING, logger='finmlkit.bar.data_model'):
        _hourly('2021-01-01', 100).save_h5(path)
        assert not caplog.records
        _hourly('2021-01-16', 50, price=200.0).save_h5(path)
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(messages) == 1
    assert '/trades/2021-01' in messages[0] and '100' in messages[0] and '50' in messages[0]
    assert TradesData.load_trades_h5(path, key='2021-01').data['price'].tolist() == [200.0] * 50
