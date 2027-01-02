import numpy as np
from numba import njit
from numpy.typing import NDArray


@njit(nogil=True)
def ewma(y: NDArray, span: int) -> NDArray[np.float64]:
    """
    Exponentially weighted moving average (EWMA) of a 1D numpy array.
    Calculates the equivalent of ``pandas.DataFrame.ewm(...).mean()`` with
    ``adjust=True`` and ``ignore_na=False``: a NaN input repeats the last
    value, and the output is NaN until the first valid input.

    By using this weighting scheme, the function provides a more accurate and
    unbiased estimate of the EWMA, especially in the early stages of the data
    series.

    :param y: A one-dimensional numpy array of floats.
    :param span: The decay window, or 'span'. Determines how many past points
        meaningfully impact the EWMA value.
    :returns: The EWMA vector, same length and shape as `y`.
    :raises ValueError: If `span` is less than 1.

    .. note::
        This function adjusts for small sample sizes by dividing by the
        cumulative weight. For more information, see:
        https://terbe.dev/blog/posts/exponentially-weighted-moving-average
    """
    n = y.shape[0]
    ewma = np.empty(n, dtype=np.float64)  # Container for the EWMA values

    # If span is less than 1, raise an error
    if span < 1:
        raise ValueError(
            "span size is less than or equal to 1. "
            "Please provide a span size greater than 1."
        )

    alpha = 2.0 / (span + 1.0)
    u_t = 0.0  # Initial value for numerator
    v_t = 0.0  # Initial value for denominator

    for t in range(n):
        # Decay the numerator and denominator
        u_t = (1.0 - alpha) * u_t
        v_t = (1.0 - alpha) * v_t
        if np.isnan(y[t]):
            # Carry the last value forward
            ewma[t] = ewma[t - 1] if t > 0 else np.nan
        else:
            u_t += y[t]
            v_t += 1.0
            # Calculate the EWMA
            ewma[t] = u_t / v_t

    return ewma


@njit(nogil=True)
def _sma_window_sum(
    array: NDArray[np.float64], start: int, end: int
) -> tuple[int, float, float]:
    """Compute NaN count and TwoSum (hi, lo) of array[start:end + 1]."""
    hi = 0.0
    lo = 0.0
    nan_count = 0
    for j in range(start, end + 1):
        val = array[j]
        if np.isnan(val):
            nan_count += 1
        elif np.isfinite(val) and np.isfinite(hi):
            t = hi + val
            v = t - hi
            lo += (hi - (t - v)) + (val - v)
            hi = t
        else:
            hi += val
            lo = 0.0
    return nan_count, hi, lo


@njit(nogil=True)
def sma(array: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """
    Calculate Simple Moving Average (SMA) in O(N) using a single-pass
    compensated sliding window sum.

    Processes NaN-free spans in 16-element parallel-prefix blocks with
    block-level Knuth TwoSum compensation and falls back to scalar TwoSum
    around NaNs, infinities, or extreme scale transitions. NaN handling
    matches ``np.sum`` over each window (outputs NaN while any NaN is in
    the window and recovers cleanly once NaNs slide out).

    :param array: np.array, input array to calculate SMA
    :param window: int, window for the rolling average (must be >= 1)
    :return: np.array, SMA values (float64)
    :raises ValueError: If ``window <= 0``.
    """
    n = len(array)
    if window <= 0:
        raise ValueError("window must be greater than 0.")

    out = np.empty(n, dtype=np.float64)
    out.fill(np.nan)

    if n == 0 or window > n:
        return out

    if window == 1:
        for i in range(n):
            out[i] = array[i]
        return out

    nan_count, hi, lo = _sma_window_sum(array, 0, window - 1)
    s = hi + lo
    inv_window = 1.0 / window
    if nan_count == 0:
        out[window - 1] = s * inv_window

    refresh_period = window if window > 16384 else 16384
    steps_since_refresh = 0
    i = window
    while i < n:
        if nan_count == 0 and i + 16 <= n:
            bad = False
            for k in range(16):
                v_old = array[i - window + k]
                v_new = array[i + k]
                if not np.isfinite(v_old) or not np.isfinite(v_new):
                    bad = True
            if not bad:
                d0 = array[i] - array[i - window]
                d1 = array[i + 1] - array[i - window + 1]
                d2 = array[i + 2] - array[i - window + 2]
                d3 = array[i + 3] - array[i - window + 3]
                d01 = d0 + d1
                d23 = d2 + d3
                b0 = d01 + d23

                d4 = array[i + 4] - array[i - window + 4]
                d5 = array[i + 5] - array[i - window + 5]
                d6 = array[i + 6] - array[i - window + 6]
                d7 = array[i + 7] - array[i - window + 7]
                d45 = d4 + d5
                d67 = d6 + d7
                b1 = d45 + d67

                d8 = array[i + 8] - array[i - window + 8]
                d9 = array[i + 9] - array[i - window + 9]
                d10 = array[i + 10] - array[i - window + 10]
                d11 = array[i + 11] - array[i - window + 11]
                d89 = d8 + d9
                d1011 = d10 + d11
                b2 = d89 + d1011

                d12 = array[i + 12] - array[i - window + 12]
                d13 = array[i + 13] - array[i - window + 13]
                d14 = array[i + 14] - array[i - window + 14]
                d15 = array[i + 15] - array[i - window + 15]
                d1213 = d12 + d13
                d1415 = d14 + d15
                b3 = d1213 + d1415

                dtot = (b0 + b1) + (b2 + b3)
                t = hi + dtot
                v = t - hi
                lo_new = lo + (hi - (t - v)) + (dtot - v)
                hi_new = t
                s_new = hi_new + lo_new

                ab0 = abs(b0)
                ab1 = abs(b1)
                ab2 = abs(b2)
                ab3 = abs(b3)
                max_b = ab0 if ab0 > ab1 else ab1
                if ab2 > max_b:
                    max_b = ab2
                if ab3 > max_b:
                    max_b = ab3

                if (
                    not np.isfinite(hi_new)
                    or not np.isfinite(lo_new)
                    or abs(s_new) < 1e-4 * max_b
                ):
                    # Extreme scale transition/cancellation inside this block:
                    # fall through to exact scalar TwoSum for element i.
                    pass
                else:
                    s1 = s + b0
                    out[i] = (s + d0) * inv_window
                    out[i + 1] = (s + d01) * inv_window
                    out[i + 2] = (s + d01 + d2) * inv_window
                    out[i + 3] = s1 * inv_window

                    s2 = s1 + b1
                    out[i + 4] = (s1 + d4) * inv_window
                    out[i + 5] = (s1 + d45) * inv_window
                    out[i + 6] = (s1 + d45 + d6) * inv_window
                    out[i + 7] = s2 * inv_window

                    s3 = s2 + b2
                    out[i + 8] = (s2 + d8) * inv_window
                    out[i + 9] = (s2 + d89) * inv_window
                    out[i + 10] = (s2 + d89 + d10) * inv_window
                    out[i + 11] = s3 * inv_window

                    out[i + 12] = (s3 + d12) * inv_window
                    out[i + 13] = (s3 + d1213) * inv_window
                    out[i + 14] = (s3 + d1213 + d14) * inv_window
                    out[i + 15] = s_new * inv_window

                    hi = hi_new
                    lo = lo_new
                    s = s_new
                    steps_since_refresh += 16
                    if steps_since_refresh >= refresh_period:
                        nan_count, hi, lo = _sma_window_sum(
                            array, i + 16 - window, i + 15
                        )
                        s = hi + lo
                        steps_since_refresh = 0
                    i += 16
                    continue

        x_old = array[i - window]
        if np.isnan(x_old):
            nan_count -= 1
        elif np.isfinite(x_old) and np.isfinite(hi):
            t = hi - x_old
            v = t - hi
            lo += (hi - (t - v)) + (-x_old - v)
            hi = t
        else:
            hi -= x_old
            lo = 0.0

        x_new = array[i]
        if np.isnan(x_new):
            nan_count += 1
        elif np.isfinite(x_new) and np.isfinite(hi):
            t = hi + x_new
            v = t - hi
            lo += (hi - (t - v)) + (x_new - v)
            hi = t
        else:
            hi += x_new
            lo = 0.0

        steps_since_refresh += 1
        if (
            not np.isfinite(hi)
            or not np.isfinite(lo)
            or (nan_count == 0 and steps_since_refresh >= refresh_period)
        ):
            nan_count, hi, lo = _sma_window_sum(array, i - window + 1, i)
            steps_since_refresh = 0
        s = hi + lo
        if nan_count == 0:
            out[i] = s * inv_window
        i += 1

    return out
