import multiprocessing as mp
import os
import signal

import numpy as np
import pandas as pd
import pytest
import tables

import finmlkit.bar.data_model as dm
from finmlkit.bar.data_model import TradesData
from finmlkit.bar.io import H5Inspector

load_group = dm._load_single_h5_group


def _trades(start, n, ids=None):
    ts = pd.Timestamp(start).value // 10**6 + np.arange(n) * 1000
    ids = np.arange(n) if ids is None else ids
    return TradesData(ts, 100.0 + np.arange(n), np.ones(n), ids, timestamp_unit='ms', preprocess=True)


@pytest.fixture
def three_months(tmp_path):
    path = str(tmp_path / 'm.h5')
    for month in (1, 2, 3):
        _trades(f'2021-{month:02d}-01', 100).save_h5(path)
    return path


def _corrupt(path, key):
    with tables.open_file(path) as h5:
        chunk = h5.get_node(key).table.chunk_info((0,))
    with open(path, 'r+b') as f:
        f.seek(chunk.offset)
        f.write(b'\xff' * int(chunk.size))


def _load_group_killed_in_march_worker(args):
    if args[1].endswith('03') and mp.parent_process() is not None:
        os.kill(os.getpid(), signal.SIGKILL)
    return load_group(args)


@pytest.mark.parametrize('chunks', [
    [('2021-01-01', 100), ('2021-01-16', 50)],
    [('2021-01-16', 50), ('2021-01-01', 100)],
])
def test_append_keeps_whole_month_discoverable(tmp_path, chunks):
    path = str(tmp_path / 'a.h5')
    for start, n in chunks:
        _trades(start, n).save_h5(path, overwrite_month=False)

    meta = H5Inspector(path).get_metadata('/trades/2021-01')
    assert meta['record_count'] == 150
    assert meta['first_timestamp'] == pd.Timestamp('2021-01-01').value
    assert meta['last_timestamp'] == pd.Timestamp('2021-01-16 00:00:49').value
    assert len(TradesData.load_trades_h5(path, start_time='2021-01-01', end_time='2021-01-10').data) == 100
    assert len(TradesData.load_trades_h5(path, start_time='2021-01-16').data) == 50


def test_append_combines_integrity_metadata(tmp_path):
    path = str(tmp_path / 'a.h5')
    duplicated_and_gapped = np.array([0, 1, 1, 5])
    _trades('2021-01-01', 4, duplicated_and_gapped).save_h5(path)
    _trades('2021-01-16', 7).save_h5(path, overwrite_month=False)

    meta = H5Inspector(path).get_metadata('/trades/2021-01')
    assert not meta['data_integrity_ok']
    assert meta['missing_pct'] == pytest.approx(3 / 10 * 100)


@pytest.mark.parametrize('enable_multiprocessing', [True, False])
def test_unreadable_month_raises_naming_the_key(three_months, enable_multiprocessing):
    _corrupt(three_months, '/trades/2021-02')
    with pytest.raises(RuntimeError, match='/trades/2021-02'):
        TradesData.load_trades_h5(three_months, enable_multiprocessing=enable_multiprocessing, n_workers=2)


def test_killed_worker_falls_back_to_a_complete_sequential_load(three_months, monkeypatch):
    monkeypatch.setattr(dm, '_load_single_h5_group', _load_group_killed_in_march_worker)
    data = TradesData.load_trades_h5(three_months, n_workers=3).data
    assert data.index.month.value_counts().to_dict() == {1: 100, 2: 100, 3: 100}
