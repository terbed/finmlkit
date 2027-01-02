import numpy as np
from numba import njit
from numpy.typing import NDArray
from typing import Tuple


@njit(nogil=True)
def average_uniqueness(
        timestamps: NDArray[np.int64],
        event_idxs: NDArray[np.int64],
        touch_idxs: NDArray[np.int64]
) -> tuple[NDArray[np.float64], NDArray[np.int32]]:
    """
    Calculate the uniqueness weights for the overlapping label.
    Based on Advances in Financial Machine Learning, Chapter 4, page 61.

    :param timestamps: Timestamps in nanoseconds for the close prices series.
    :param event_idxs: Indices of the labeled events (subset of timestamps).
    :param touch_idxs: Touch indices for the given events.
    :returns: Tuple ``(weights, concurrency)`` where ``weights`` are the
        uniqueness weights in [0, 1] and ``concurrency`` counts overlapping
        labels at each timestamp.
    :raises ValueError: If event_idxs and touch_idxs differ in length or
        contain out-of-bounds or inverted intervals.
    """
    if len(event_idxs) != len(touch_idxs):
        raise ValueError(
            "Timestamps and lookahead indices must have the same length."
        )

    n = len(timestamps)
    n_events = len(event_idxs)

    concurrency = np.zeros(n, dtype=np.int32)
    weights = np.zeros(n_events, dtype=np.float64)

    if n_events == 0:
        return weights, concurrency

    # Reuse inv_prefix as the difference array (integers <= 2^53 are exact in
    # float64), then convert in place to fractional reciprocal concurrency
    # (c > 1) while tracking isolated timestamps (c == 1) in an exact integer
    # prefix sum. Isolated events evaluate to exact 1.0 with zero float drift.
    inv_prefix = np.zeros(n + 1, dtype=np.float64)
    for i in range(n_events):
        start_idx = event_idxs[i]
        end_idx = touch_idxs[i]
        if start_idx < 0 or end_idx >= n or start_idx > end_idx:
            raise ValueError(
                "Event indices must satisfy "
                "0 <= start_idx <= end_idx < len(timestamps)."
            )
        inv_prefix[start_idx] += 1.0
        inv_prefix[end_idx + 1] -= 1.0

    ones_prefix = np.zeros(n + 1, dtype=np.int32)
    running = 0.0
    for t in range(n):
        running += inv_prefix[t]
        c = np.int32(running)
        concurrency[t] = c
        if c == 1:
            ones_prefix[t] = 1
            inv_prefix[t] = 0.0
        elif c > 1:
            inv_prefix[t] = 1.0 / running
        else:
            inv_prefix[t] = 0.0

    acc_f = 0.0
    acc_1 = np.int32(0)
    for t in range(n):
        vf = inv_prefix[t]
        v1 = ones_prefix[t]
        inv_prefix[t] = acc_f
        ones_prefix[t] = acc_1
        acc_f += vf
        acc_1 += v1
    inv_prefix[n] = acc_f
    ones_prefix[n] = acc_1

    for i in range(n_events):
        start_idx = event_idxs[i]
        end_idx = touch_idxs[i]
        weights[i] = (
            (ones_prefix[end_idx + 1] - ones_prefix[start_idx])
            + (inv_prefix[end_idx + 1] - inv_prefix[start_idx])
        ) / (end_idx - start_idx + 1)

    return weights, concurrency


@njit(nogil=True)
def return_attribution(event_idxs: NDArray[np.int64],
                       touch_idxs: NDArray[np.int64],
                       close: NDArray[np.float64],
                       concurrency: NDArray[np.int32],
                       normalize: bool
                       ) -> NDArray[np.float64]:
    """
    Assign more weights to samples with higher return attribution.
    Advances in Financial Machine Learning, Chapter 4, page 68.

    :param event_idxs: Event indices where the label starts.
    :param touch_idxs: Touch indices where the label ends.
    :param close: Close price array.
    :param concurrency: Concurrency array indicating how many labels overlap
        at each timestamp (from ``average_uniqueness``).
    :param normalize: If True, normalize weights to sum to number of events.
    :return: NDArray[np.float64]
        An array of return attribution weights for each event.
    """
    n_events = len(event_idxs)
    n = len(close)
    weights = np.zeros(n_events, dtype=np.float64)

    if n_events == 0:
        if normalize:
            raise ValueError(
                "Sum of weights is zero or negative, cannot normalize."
            )
        return weights

    # Single pass: build exclusive weighted log-return prefix sum without
    # allocating log_rets or computing per-step divisions.
    weighted_prefix = np.empty(n + 1, dtype=np.float64)
    weighted_prefix[0] = 0.0
    acc = 0.0
    prev_valid = close[0] > 0.0
    prev_log = np.log(close[0]) if prev_valid else 0.0

    for t in range(1, n):
        weighted_prefix[t] = acc
        c_curr = close[t]
        if c_curr > 0.0:
            curr_log = np.log(c_curr)
            if prev_valid:
                c = concurrency[t]
                if c > 0:
                    acc += (curr_log - prev_log) / c
            prev_log = curr_log
            prev_valid = True
        else:
            prev_valid = False
    weighted_prefix[n] = acc

    for i in range(n_events):
        start_idx = event_idxs[i]
        end_idx = touch_idxs[i]
        weights[i] = abs(
            weighted_prefix[end_idx + 1] - weighted_prefix[start_idx]
        )

    if normalize:
        # Normalize the weight to sum up to n_events
        sum_weights = np.sum(weights)
        if sum_weights <= 0.:
            raise ValueError(
                "Sum of weights is zero or negative, cannot normalize."
            )
        weights *= n_events / sum_weights

    return weights


@njit(nogil=True)
def time_decay(
        avg_uniqueness: NDArray[np.float64],
        last_weight: float
) -> NDArray[np.float64]:
    """
    Apply linear time decay based on the average uniqueness weights.
    Newest observation assigned with 1.0 and oldest with `last_weight`.
    If `last_weight` is negative, the oldest portion
    (n_events * last_weight) is erased (assigned with 0.0).
    Advances in Financial Machine Learning, Chapter 4, page 70.

    :param avg_uniqueness: Average uniqueness weights from
        `average_uniqueness`.
    :param last_weight: Weight assigned to the last sample (1.0 = no decay).
    :return: An array of time-decayed weights [0, 1] for each event.
    :raises ValueError: The sum of all average uniqueness weights must be
        greater than 0, and `last_weight` must be in [-1, 1].
    """
    if not -1.0 <= last_weight <= 1.0:
        raise ValueError("last_weight must lie in [-1, 1]")

    cum_avg_uniqueness = np.cumsum(avg_uniqueness)
    if cum_avg_uniqueness[-1] == 0.0:
        raise ValueError(
            "The sum of all average uniqueness weights must be grater than 0."
        )

    if last_weight >= 0.0:
        slope = (1. - last_weight) / cum_avg_uniqueness[-1]
    else:
        slope = 1. / ((last_weight + 1.) * cum_avg_uniqueness[-1])

    const = 1. - slope * cum_avg_uniqueness[-1]
    weights = const + slope * cum_avg_uniqueness

    # clip negative part caused by truncation to exactly zero
    if last_weight < 0.0:
        weights = np.maximum(weights, 0.0)

    return weights


@njit(nogil=True)
def class_balance_weights(
        labels: NDArray[np.int8],
        base_w: NDArray[np.float64]
) -> Tuple[
    NDArray[np.int8],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """
    Run this function after all other sample weights have been calculated and
    combined into `base_w`.
    Calculate the class balance weights for the given label using the base
    sample weights.

    :param labels: The label (e.g., -1, 0, 1) for the given events.
    :param base_w: Base weights for the given label (e.g., avg_uniqueness
        weights, vertical barrier weights, return attribution, time-decay
        combined). Number of class elements is a weighted sum.
    :returns: A tuple containing:
        - The identified classes.
        - Corresponding class weights.
        - Number of class elements per label as a sum of sample weights.
        - Final weights array per sample: class weights * base weights.
    """

    n_samples = len(labels)
    unique_labels = np.unique(labels)
    n_classes = len(unique_labels)
    sum_w_class = np.zeros(n_classes, dtype=np.float64)
    class_weights = np.zeros(n_classes, dtype=np.float64)
    final_weights = np.zeros(n_samples, dtype=np.float64)

    # Cumulate weighted sum for each class
    for i in range(n_samples):
        label_idx = np.searchsorted(unique_labels, labels[i])
        sum_w_class[label_idx] += base_w[i]

    total_weights = np.sum(sum_w_class)

    # Calculate the class balance weights
    for c in range(n_classes):
        class_weights[c] = (
            total_weights / (n_classes * sum_w_class[c])
            if sum_w_class[c] > 0.
            else 0.0
        )

    # Calculate the final weights
    for i in range(n_samples):
        label_idx = np.searchsorted(unique_labels, labels[i])
        final_weights[i] = base_w[i] * class_weights[label_idx]

    return unique_labels, class_weights, sum_w_class, final_weights
