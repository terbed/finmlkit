import numpy as np
import pytest

from finmlkit.label.weights import average_uniqueness, return_attribution


def _reference_average_uniqueness(
    timestamps: np.ndarray,
    event_idxs: np.ndarray,
    touch_idxs: np.ndarray,
):
    n = len(timestamps)
    n_events = len(event_idxs)
    concurrency = np.zeros(n, dtype=np.int32)
    for i in range(n_events):
        concurrency[event_idxs[i]:touch_idxs[i] + 1] += 1
    weights = np.zeros(n_events, dtype=np.float64)
    for i in range(n_events):
        sl = concurrency[event_idxs[i]:touch_idxs[i] + 1]
        weights[i] = np.mean(1.0 / sl)
    return weights, concurrency


def _reference_return_attribution(
    event_idxs: np.ndarray,
    touch_idxs: np.ndarray,
    close: np.ndarray,
    concurrency: np.ndarray,
    normalize: bool,
) -> np.ndarray:
    n = len(close)
    log_rets = np.full(n, np.nan, dtype=np.float64)
    for i in range(1, n):
        if close[i - 1] > 0.0 and close[i] > 0.0:
            log_rets[i] = np.log(close[i] / close[i - 1])
    weights = np.zeros(len(event_idxs), dtype=np.float64)
    for i in range(len(event_idxs)):
        w = 0.0
        for j in range(event_idxs[i], touch_idxs[i] + 1):
            if concurrency[j] > 0 and not np.isnan(log_rets[j]):
                w += log_rets[j] / concurrency[j]
        weights[i] = abs(w)
    if normalize:
        total = np.sum(weights)
        if total <= 0.0:
            raise ValueError(
                "Sum of weights is zero or negative, cannot normalize."
            )
        weights *= len(event_idxs) / total
    return weights


@pytest.mark.parametrize("n", [1, 5, 50, 500])
@pytest.mark.parametrize("span", [0, 1, 5, 25, 100])
def test_average_uniqueness_matches_reference(n, span):
    rng = np.random.default_rng(100 + n + span)
    timestamps = np.arange(n, dtype=np.int64)
    n_events = max(1, n // 3)
    starts = rng.integers(0, n, size=n_events, dtype=np.int64)
    ends = np.minimum(starts + rng.integers(0, span + 1, size=n_events), n - 1)

    got_w, got_c = average_uniqueness(timestamps, starts, ends)
    ref_w, ref_c = _reference_average_uniqueness(timestamps, starts, ends)

    np.testing.assert_array_equal(got_c, ref_c)
    np.testing.assert_allclose(got_w, ref_w, atol=1e-12, rtol=1e-12)


def test_average_uniqueness_empty_and_full_overlap_and_boundaries():
    # Empty timestamps and empty events
    w, c = average_uniqueness(
        np.array([], dtype=np.int64),
        np.array([], dtype=np.int64),
        np.array([], dtype=np.int64),
    )
    assert len(w) == 0 and len(c) == 0

    # Empty events with non-empty timestamps
    ts = np.arange(10, dtype=np.int64)
    w, c = average_uniqueness(
        ts, np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    )
    assert len(w) == 0
    np.testing.assert_array_equal(c, np.zeros(10, dtype=np.int32))

    # Full overlap across entire array (touches index 0 and index n - 1)
    n = 500
    ts = np.arange(n, dtype=np.int64)
    starts = np.zeros(20, dtype=np.int64)
    ends = np.full(20, n - 1, dtype=np.int64)
    got_w, got_c = average_uniqueness(ts, starts, ends)
    ref_w, ref_c = _reference_average_uniqueness(ts, starts, ends)
    np.testing.assert_array_equal(got_c, ref_c)
    np.testing.assert_allclose(got_w, ref_w, atol=1e-13, rtol=1e-13)


def test_average_uniqueness_invalid_bounds():
    ts = np.arange(5, dtype=np.int64)
    with pytest.raises(ValueError, match="Event indices"):
        average_uniqueness(
            ts, np.array([-1], dtype=np.int64), np.array([2], dtype=np.int64)
        )
    with pytest.raises(ValueError, match="Event indices"):
        average_uniqueness(
            ts, np.array([3], dtype=np.int64), np.array([2], dtype=np.int64)
        )
    with pytest.raises(ValueError, match="Event indices"):
        average_uniqueness(
            ts, np.array([1], dtype=np.int64), np.array([5], dtype=np.int64)
        )


@pytest.mark.parametrize("span", [0, 1, 10, 150, 500])
@pytest.mark.parametrize("normalize", [False, True])
def test_return_attribution_matches_reference(span, normalize):
    rng = np.random.default_rng(2027 + span)
    n = 1500
    timestamps = np.arange(n, dtype=np.int64)
    starts = np.sort(rng.integers(0, n - span, size=250, dtype=np.int64))
    ends = np.minimum(starts + span, n - 1)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.015, size=n)))

    _, conc = average_uniqueness(timestamps, starts, ends)
    got = return_attribution(starts, ends, close, conc, normalize)
    ref = _reference_return_attribution(starts, ends, close, conc, normalize)

    np.testing.assert_allclose(got, ref, atol=1e-12, rtol=1e-12)
    if normalize:
        np.testing.assert_allclose(np.sum(got), len(starts), atol=1e-11)


def test_return_attribution_zero_and_nan_prices_and_zero_concurrency():
    close = np.array(
        [100.0, 105.0, 0.0, 110.0, 112.0, np.nan, 120.0, 126.0, 130.0, 135.0],
        dtype=np.float64,
    )
    starts = np.array([0, 2, 4, 6], dtype=np.int64)
    ends = np.array([3, 5, 8, 9], dtype=np.int64)
    conc = np.array([1, 2, 0, 1, 2, 1, 0, 2, 1, 1], dtype=np.int32)

    got = return_attribution(starts, ends, close, conc, False)
    ref = _reference_return_attribution(starts, ends, close, conc, False)
    np.testing.assert_allclose(got, ref, atol=1e-12, rtol=1e-12)

    # Non-positive first price recovers once two consecutive positives occur
    close_zero_first = np.array(
        [0.0, 100.0, 110.0, 121.0], dtype=np.float64
    )
    got_zf = return_attribution(
        np.array([0], dtype=np.int64),
        np.array([3], dtype=np.int64),
        close_zero_first,
        np.ones(4, dtype=np.int32),
        False,
    )
    assert abs(got_zf[0] - np.log(1.21)) < 1e-12


def test_return_attribution_empty_and_zero_sum_normalize():
    # Empty events, normalize=False returns empty array
    out = return_attribution(
        np.array([], dtype=np.int64),
        np.array([], dtype=np.int64),
        np.array([100.0, 101.0], dtype=np.float64),
        np.array([1, 1], dtype=np.int32),
        False,
    )
    assert len(out) == 0

    # Empty events, normalize=True raises ValueError
    with pytest.raises(ValueError, match="Sum of weights"):
        return_attribution(
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
            np.array([100.0, 101.0], dtype=np.float64),
            np.array([1, 1], dtype=np.int32),
            True,
        )

    # Constant prices with normalize=True raises ValueError
    with pytest.raises(ValueError, match="Sum of weights"):
        return_attribution(
            np.array([0], dtype=np.int64),
            np.array([2], dtype=np.int64),
            np.array([100.0, 100.0, 100.0], dtype=np.float64),
            np.array([1, 1, 1], dtype=np.int32),
            True,
        )
