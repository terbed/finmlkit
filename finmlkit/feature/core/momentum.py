from numba import njit, prange
import numpy as np
from numpy.typing import NDArray


@njit(nogil=True, parallel=True)
def roc(price: NDArray, period: int) -> NDArray:
    """
    Calculate the Rate of Change (ROC) feature.

    :param price: np.array, an array of prices.
    :param period: int, the period over which to calculate ROC.
    :return: np.array, ROC values.
    """
    n = len(price)
    roc = np.empty(n, dtype=np.float64)
    roc[:period] = np.nan  # First 'period' values are NaN

    for i in range(period, n):
        roc[i] = ((price[i] - price[i - period]) / price[i - period]) * 100

    return roc


@njit(nogil=True)
def rsi_wilder(close: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """
    Calculate the Relative Strength Index (RSI) using Wilder's smoothing method.
    :param close: A one-dimensional numpy array of closing prices.
    :param window: The number of periods to use for the RSI calculation, default is 14.
    :return: A one-dimensional numpy array of RSI values, same length as `close`. 100 when there is no average loss.
        Leading NaNs are skipped: the calculation starts at the first valid close.
        After that, the changes into and out of a NaN close count as no change.
    """
    n = close.size
    out = np.empty(n, np.float64)

    start = 0
    while start < n and np.isnan(close[start]):
        start += 1
    window_end = start + window
    out[:min(window_end, n)] = np.nan

    if n <= window_end:
        return out                      # not enough data

    # ----- first window (indices start+1 … start+window) -----
    sum_gain = 0.0
    sum_loss = 0.0
    for i in range(start + 1, window_end + 1):
        diff = close[i] - close[i - 1]
        if diff > 0.0:
            sum_gain += diff
        elif diff < 0.0:
            sum_loss += -diff

    avg_gain = sum_gain / window
    avg_loss = sum_loss / window
    out[window_end] = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss) if avg_loss != 0 else 100.0

    # ----- Wilder smoothing -----
    for i in range(window_end + 1, n):
        diff = close[i] - close[i - 1]
        gain = diff if diff > 0.0 else 0.0
        loss = -diff if diff < 0.0 else 0.0

        avg_gain = ((window - 1) * avg_gain + gain) / window
        avg_loss = ((window - 1) * avg_loss + loss) / window

        out[i] = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss) if avg_loss != 0 else 100.0

    return out


@njit(nogil=True)
def stoch_k(
        close: NDArray[np.float64],
        low: NDArray[np.float64],
        high: NDArray[np.float64],
        length: int
) -> NDArray[np.float64]:
    """
    Calculate the Stochastic Oscillator %K value.

    :param close: A one-dimensional numpy array of closing prices
    :param low: A one-dimensional numpy array of low prices
    :param high: A one-dimensional numpy array of high prices
    :param length: The lookback period for the stochastic calculation
    :return: A one-dimensional numpy array of %K values, same length as input arrays
    """
    n = close.size
    out = np.empty(n, np.float64)
    out[:length - 1] = np.nan

    if n < length:
        return out

    # initial window; lo_idx/hi_idx == -1 tracks a NaN in the current window
    lo_idx = np.argmin(low[:length])
    lo = np.float64(low[lo_idx])
    if np.isnan(lo):
        lo_idx = -1

    hi_idx = np.argmax(high[:length])
    hi = np.float64(high[hi_idx])
    if np.isnan(hi):
        hi_idx = -1

    out[length - 1] = (
        100.0 * (close[length - 1] - lo) / (hi - lo)
        if (lo_idx >= 0 and hi_idx >= 0 and hi > lo)
        else np.nan
    )

    # rolling update
    for t in range(length, n):
        # Track min/max indices and NaN presence so NaNs neither get swallowed nor poison later windows
        out_idx = t - length
        win_start = out_idx + 1

        if lo_idx == -1:
            if np.isnan(low[out_idx]):
                lo_idx = win_start + np.argmin(low[win_start : t + 1])
                lo = np.float64(low[lo_idx])
                if np.isnan(lo):
                    lo_idx = -1
        elif np.isnan(low[t]):
            lo_idx = -1
            lo = np.nan
        elif low[t] <= lo:
            lo = np.float64(low[t])
            lo_idx = t
        elif out_idx == lo_idx:
            lo_idx = win_start + np.argmin(low[win_start : t + 1])
            lo = np.float64(low[lo_idx])
            if np.isnan(lo):
                lo_idx = -1

        if hi_idx == -1:
            if np.isnan(high[out_idx]):
                hi_idx = win_start + np.argmax(high[win_start : t + 1])
                hi = np.float64(high[hi_idx])
                if np.isnan(hi):
                    hi_idx = -1
        elif np.isnan(high[t]):
            hi_idx = -1
            hi = np.nan
        elif high[t] >= hi:
            hi = np.float64(high[t])
            hi_idx = t
        elif out_idx == hi_idx:
            hi_idx = win_start + np.argmax(high[win_start : t + 1])
            hi = np.float64(high[hi_idx])
            if np.isnan(hi):
                hi_idx = -1

        out[t] = 100.0 * (close[t] - lo) / (hi - lo) if (lo_idx >= 0 and hi_idx >= 0 and hi > lo) else np.nan

    return out