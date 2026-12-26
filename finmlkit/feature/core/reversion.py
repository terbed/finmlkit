"""
Implements mean reversion features.
"""
import numpy as np
from numpy.typing import NDArray
from numba import njit, prange


@njit(nogil=True)
def vwap_distance(close: NDArray[np.float64],
                  volume: NDArray[np.float64],
                  n_periods: int,
                  is_log: bool
                  ) -> NDArray[np.float64]:
    """
    Calculate the distance of the current price from the VWAP (Volume Weighted Average Price).
    The VWAP is calculated over a specified number of periods, and the distance is expressed as a percentage.
    :param close: close price series
    :param volume: corresponding volume series
    :param n_periods: number of periods to calculate VWAP
    :param is_log: if True, calculate log distance
    :return: array of distances from VWAP. A window without any volume repeats the previous value,
        a window containing a NaN input gives NaN.
    """
    close = np.asarray(close, dtype=np.float64)
    volume = np.asarray(volume, dtype=np.float64)

    n = close.size
    out = np.empty(n, np.float64)
    out[:n_periods] = np.nan        # fill first window

    if n < n_periods:
        return out

    wsum = 0.0     # Σ P·V
    vsum = 0.0     # Σ V
    n_traded = 0   # bars with non-zero volume in the window
    n_nan = 0      # bars with NaN input in the window

    for i in range(n):
        if np.isnan(close[i]) or np.isnan(volume[i]):
            n_nan += 1
        elif volume[i] != 0:
            wsum += close[i] * volume[i]
            vsum += volume[i]
            n_traded += 1

        if i >= n_periods:
            left = i - n_periods
            if np.isnan(close[left]) or np.isnan(volume[left]):
                n_nan -= 1
            elif volume[left] != 0:
                wsum -= close[left] * volume[left]
                vsum -= volume[left]
                n_traded -= 1

        if n_traded == 0:   # drop the round-off residue of the running sums
            wsum = 0.0
            vsum = 0.0

        if i < n_periods - 1:
            continue

        if n_nan > 0:
            out[i] = np.nan
        elif vsum > 0:
            if is_log:
                out[i] = np.log(close[i] / (wsum / vsum))
            else:
                out[i] = close[i] / (wsum / vsum) - 1.0
        elif i >= n_periods:               # empty 4-h window (extremely rare)
            out[i] = out[i-1]

    return out
