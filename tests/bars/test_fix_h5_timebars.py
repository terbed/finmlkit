import numpy as np
import pandas as pd
import pytest

from finmlkit.bar.data_model import TradesData
from finmlkit.bar.io import AddTimeBarH5, TimeBarReader


def _save_bars(path, timestamps, prices):
    ts = pd.DatetimeIndex(timestamps).as_unit('ns').asi8
    n = len(ts)
    TradesData(ts, np.asarray(prices, dtype=np.float64), np.ones(n), np.arange(n),
               timestamp_unit='ns', preprocess=True).save_h5(path)
    AddTimeBarH5(path).process_all(overwrite=True)
    return TimeBarReader(path)


def _save_minutes(path, start, end):
    """One trade per minute, half a second before the minute ends."""
    closes = pd.date_range(start, end, freq='1min', inclusive='right')
    return _save_bars(path, closes - pd.Timedelta('0.5s'), np.arange(len(closes)))


@pytest.fixture
def trades_h5(tmp_path):
    path = str(tmp_path / 't.h5')
    ts = pd.Timestamp('2021-01-01').value + np.arange(5) * 10**9
    TradesData(ts, np.arange(5) + 1.0, np.ones(5), np.arange(5), timestamp_unit='ns', preprocess=True).save_h5(path)
    return path


def test_constructor_accepts_short_keys(trades_h5):
    assert AddTimeBarH5(trades_h5, keys=['2021-01']).process_all() == {'/trades/2021-01': True}
    assert TimeBarReader(trades_h5).list_keys() == ['/klines/2021-01']


def test_constructor_still_rejects_missing_keys(trades_h5):
    with pytest.raises(KeyError, match='2021-02'):
        AddTimeBarH5(trades_h5, keys=['2021-02'])


def test_process_key_short_key_matches_full_key(trades_h5, tmp_path):
    processor = AddTimeBarH5(trades_h5)
    assert processor.process_key('/trades/2021-01')
    expected = TimeBarReader(trades_h5).read()

    assert not processor.process_key('2021-01')
    assert processor.process_key('2021-01', overwrite=True)

    pd.testing.assert_frame_equal(TimeBarReader(trades_h5).read(), expected)
    with pd.HDFStore(trades_h5, mode='r') as store:
        assert '/2021-01' not in store.keys()


def test_bar_closing_at_midnight_belongs_to_the_day_it_covers(tmp_path):
    reader = _save_bars(str(tmp_path / 'b.h5'),
                        ['2021-01-01 00:00:30.5', '2021-01-01 23:59:59.5', '2021-01-02 00:00:10.5'],
                        [1, 999, 2])
    daily = reader.read(timeframe='1D')
    assert daily.index.tolist() == [pd.Timestamp('2021-01-01'), pd.Timestamp('2021-01-02')]
    assert daily['high'].tolist()[0] == 999
    assert daily['close'].tolist() == [999, 2]
    assert daily['trades'].tolist() == [2, 1]


@pytest.mark.parametrize('timeframe', ['1D', '24h'])
def test_date_range_returns_each_complete_day_in_full(tmp_path, timeframe):
    reader = _save_minutes(str(tmp_path / 'b.h5'), '2021-01-01', '2021-01-04')
    daily = reader.read('2021-01-01', '2021-01-03', timeframe=timeframe)
    assert daily['trades'].to_dict() == {pd.Timestamp(f'2021-01-0{d}'): 1440 for d in (1, 2, 3)}
    middle = reader.read('2021-01-02', '2021-01-02', timeframe=timeframe)
    assert middle['trades'].to_dict() == {pd.Timestamp('2021-01-02'): 1440}


def test_incomplete_last_day_is_dropped(tmp_path):
    reader = _save_minutes(str(tmp_path / 'b.h5'), '2021-01-01', '2021-01-03 12:00')
    daily = reader.read('2021-01-01', '2021-01-03', timeframe='1D')
    assert daily.index.tolist() == [pd.Timestamp('2021-01-01'), pd.Timestamp('2021-01-02')]


def test_weekly_bars_run_monday_to_sunday(tmp_path):
    reader = _save_minutes(str(tmp_path / 'b.h5'), '2021-01-04', '2021-01-20')
    weekly = reader.read('2021-01-04', '2021-01-19', timeframe='1W')
    assert weekly['trades'].to_dict() == {pd.Timestamp('2021-01-04'): 7 * 1440, pd.Timestamp('2021-01-11'): 7 * 1440}


def test_resampling_range_starting_at_last_bar_close_is_empty(tmp_path):
    reader = _save_minutes(str(tmp_path / 'b.h5'), '2021-01-01', '2021-01-02')
    last_close = reader.read().index[-1]
    assert reader.read(last_close, timeframe='1min').empty
