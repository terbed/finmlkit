"""
Correlation-based metrics for time series data.
"""
import numpy as np
from numba import njit
from numpy.typing import NDArray


@njit(nogil=True)
def _recompute_corr_window(
    price: NDArray[np.float64],
    volume: NDArray[np.float64],
    start: int,
    end: int,
) -> tuple[int, float, float, float, float, float, float, float]:
    """
    Recompute exact shifted two-pass centered moments for [start, end].
    Shifting by the first valid pair (x0, y0) preserves precision under
    large constant offsets and yields exact zero variance on constant runs.
    """
    j_start = start if start > 1 else 1
    count = 0
    x0 = 0.0
    y0 = 0.0
    sum_dx = 0.0
    sum_dy = 0.0

    for j in range(j_start, end + 1):
        p_curr = price[j]
        p_prev = price[j - 1]
        v_curr = volume[j]
        if (
            not np.isnan(p_curr)
            and not np.isnan(p_prev)
            and p_prev != 0.0
            and not np.isnan(v_curr)
        ):
            x = (p_curr - p_prev) / p_prev
            y = v_curr
            if count == 0:
                x0 = x
                y0 = y
            else:
                sum_dx += x - x0
                sum_dy += y - y0
            count += 1

    if count < 2:
        return count, x0, y0, 0.0, 0.0, 0.0, 0.0, 0.0

    inv_c = 1.0 / count
    mean_dx = sum_dx * inv_c
    mean_dy = sum_dy * inv_c
    m2_x = 0.0
    m2_y = 0.0
    c_xy = 0.0

    for j in range(j_start, end + 1):
        p_curr = price[j]
        p_prev = price[j - 1]
        v_curr = volume[j]
        if (
            not np.isnan(p_curr)
            and not np.isnan(p_prev)
            and p_prev != 0.0
            and not np.isnan(v_curr)
        ):
            dx = ((p_curr - p_prev) / p_prev - x0) - mean_dx
            dy = (volume[j] - y0) - mean_dy
            m2_x += dx * dx
            m2_y += dy * dy
            c_xy += dx * dy

    return count, x0, y0, mean_dx, mean_dy, m2_x, m2_y, c_xy


@njit(nogil=True)
def _add_corr_sample(
    x_off: float,
    y_off: float,
    count: int,
    mean_dx: float,
    mean_dy: float,
    m2_x: float,
    m2_y: float,
    c_xy: float,
) -> tuple[int, float, float, float, float, float]:
    """Add one shifted valid observation to centered co-moment accumulators."""
    new_count = count + 1
    dx = x_off - mean_dx
    dy = y_off - mean_dy
    inv_c = 1.0 / new_count
    new_mean_dx = mean_dx + dx * inv_c
    new_mean_dy = mean_dy + dy * inv_c
    dx2 = x_off - new_mean_dx
    dy2 = y_off - new_mean_dy
    if new_count == 2:
        return (
            new_count, new_mean_dx, new_mean_dy,
            dx * dx2, dy * dy2, dx * dy2,
        )
    return (
        new_count,
        new_mean_dx,
        new_mean_dy,
        m2_x + dx * dx2,
        m2_y + dy * dy2,
        c_xy + dx * dy2,
    )


@njit(nogil=True)
def _remove_corr_sample(
    x_off: float,
    y_off: float,
    count: int,
    mean_dx: float,
    mean_dy: float,
    m2_x: float,
    m2_y: float,
    c_xy: float,
) -> tuple[int, float, float, float, float, float]:
    """Remove one shifted valid observation from co-moment accumulators."""
    new_count = count - 1
    if new_count == 0:
        return 0, 0.0, 0.0, 0.0, 0.0, 0.0
    dx = x_off - mean_dx
    dy = y_off - mean_dy
    inv_c = 1.0 / new_count
    new_mean_dx = mean_dx - dx * inv_c
    new_mean_dy = mean_dy - dy * inv_c
    if new_count == 1:
        return 1, new_mean_dx, new_mean_dy, 0.0, 0.0, 0.0
    dx2 = x_off - new_mean_dx
    dy2 = y_off - new_mean_dy
    return (
        new_count,
        new_mean_dx,
        new_mean_dy,
        m2_x - dx * dx2,
        m2_y - dy * dy2,
        c_xy - dx * dy2,
    )


@njit(nogil=True)
def _clamped_corr(m2_x: float, m2_y: float, c_xy: float) -> float:
    """Compute Pearson correlation clamped to [-1.0, 1.0]."""
    corr = c_xy / (np.sqrt(m2_x) * np.sqrt(m2_y))
    if corr > 1.0:
        return 1.0
    if corr < -1.0:
        return -1.0
    return corr


@njit(nogil=True)
def rolling_price_volume_correlation(price: NDArray[np.float64],
                                     volume: NDArray[np.float64],
                                     window: int) -> NDArray[np.float64]:
    """
    Calculate the rolling Pearson correlation coefficient between price
    returns and volume.

    Uses an O(N) single-pass shifted sliding centered-moment recurrence with
    adaptive refreshes on variance collapse and periodic intervals to prevent
    floating-point drift without allocating intermediate return arrays or
    window lists.

    :param price: Array of price values
    :param volume: Array of volume values
    :param window: Window size for rolling correlation
    :return: Array of correlation coefficients
    :raises ValueError: If price and volume arrays have different lengths.
    """
    n = len(price)
    if n != len(volume):
        raise ValueError("price and volume arrays must have the same length.")

    result = np.empty(n, dtype=np.float64)
    result.fill(np.nan)

    if n == 0 or window < 2 or window >= n:
        return result

    if window == 2:
        prev_r = np.nan
        prev_v = np.nan
        for i in range(1, n):
            p_curr = price[i]
            p_prev = price[i - 1]
            v_curr = volume[i]
            if (
                not np.isnan(p_curr)
                and not np.isnan(p_prev)
                and p_prev != 0.0
            ):
                r_curr = (p_curr - p_prev) / p_prev
            else:
                r_curr = np.nan

            if (
                i >= 2
                and not np.isnan(r_curr)
                and not np.isnan(v_curr)
                and not np.isnan(prev_r)
                and not np.isnan(prev_v)
            ):
                dx = r_curr - prev_r
                dy = v_curr - prev_v
                if dx != 0.0 and dy != 0.0:
                    result[i] = 1.0 if (dx > 0.0) == (dy > 0.0) else -1.0

            prev_r = r_curr
            prev_v = v_curr
        return result

    # Initialize window [1, window] (returns[0] is always NaN)
    i_start = window
    count, x0, y0, mean_dx, mean_dy, m2_x, m2_y, c_xy = _recompute_corr_window(
        price, volume, i_start - window + 1, i_start
    )

    inv_w = 1.0 / window
    refresh_period = window if window > 1024 else (8 if window < 16 else 1024)
    steps_since_refresh = 0

    p_curr = price[i_start]
    p_prev = price[i_start - 1]
    if (
        count >= 2
        and not np.isnan(p_curr)
        and not np.isnan(p_prev)
        and p_prev != 0.0
        and not np.isnan(volume[i_start])
    ):
        if m2_x > 0.0 and m2_y > 0.0:
            result[i_start] = _clamped_corr(m2_x, m2_y, c_xy)

    for i in range(i_start + 1, n):
        old_idx = i - window
        p_old = price[old_idx]
        p_old_prev = price[old_idx - 1]
        v_old = volume[old_idx]
        old_valid = (
            not np.isnan(p_old)
            and not np.isnan(p_old_prev)
            and p_old_prev != 0.0
            and not np.isnan(v_old)
        )

        p_curr = price[i]
        p_prev = price[i - 1]
        v_curr = volume[i]
        curr_valid = (
            not np.isnan(p_curr)
            and not np.isnan(p_prev)
            and p_prev != 0.0
            and not np.isnan(v_curr)
        )

        if old_valid and curr_valid:
            r_old_off = (p_old - p_old_prev) / p_old_prev - x0
            r_curr_off = (p_curr - p_prev) / p_prev - x0
            v_old_off = v_old - y0
            v_curr_off = v_curr - y0
            steps_since_refresh += 1

            if count == window:
                dx = r_curr_off - r_old_off
                dy = v_curr_off - v_old_off
                dn = r_curr_off - mean_dx
                do = r_old_off - mean_dx
                en = v_curr_off - mean_dy
                eo = v_old_off - mean_dy

                mean_dx += dx * inv_w
                mean_dy += dy * inv_w
                prev_m2_x = m2_x
                prev_m2_y = m2_y
                m2_x += dx * (dn + do - dx * inv_w)
                m2_y += dy * (en + eo - dy * inv_w)
                c_xy += dn * en - do * eo - (dx * dy) * inv_w

                needs_refresh = (
                    steps_since_refresh >= refresh_period
                    or m2_x < 0.0
                    or m2_y < 0.0
                    or (prev_m2_x > 0.0 and m2_x <= 1e-6 * prev_m2_x)
                    or (prev_m2_y > 0.0 and m2_y <= 1e-6 * prev_m2_y)
                    or c_xy * c_xy > m2_x * m2_y * (1.0 + 1e-12)
                )
                if needs_refresh:
                    (
                        count,
                        x0,
                        y0,
                        mean_dx,
                        mean_dy,
                        m2_x,
                        m2_y,
                        c_xy,
                    ) = _recompute_corr_window(
                        price, volume, i - window + 1, i
                    )
                    steps_since_refresh = 0
            else:
                prev_m2_x = m2_x
                prev_m2_y = m2_y
                (
                    count,
                    mean_dx,
                    mean_dy,
                    m2_x,
                    m2_y,
                    c_xy,
                ) = _remove_corr_sample(
                    r_old_off, v_old_off, count, mean_dx, mean_dy,
                    m2_x, m2_y, c_xy,
                )
                collapsed = count <= 1 or (
                    m2_x < 0.0
                    or m2_y < 0.0
                    or (prev_m2_x > 0.0 and m2_x <= 1e-6 * prev_m2_x)
                    or (prev_m2_y > 0.0 and m2_y <= 1e-6 * prev_m2_y)
                )
                (
                    count,
                    mean_dx,
                    mean_dy,
                    m2_x,
                    m2_y,
                    c_xy,
                ) = _add_corr_sample(
                    r_curr_off, v_curr_off, count, mean_dx, mean_dy,
                    m2_x, m2_y, c_xy,
                )
                if (
                    collapsed
                    or steps_since_refresh >= refresh_period
                    or m2_x < 0.0
                    or m2_y < 0.0
                ):
                    (
                        count,
                        x0,
                        y0,
                        mean_dx,
                        mean_dy,
                        m2_x,
                        m2_y,
                        c_xy,
                    ) = _recompute_corr_window(
                        price, volume, i - window + 1, i
                    )
                    steps_since_refresh = 0

            if count >= 2 and m2_x > 0.0 and m2_y > 0.0:
                result[i] = _clamped_corr(m2_x, m2_y, c_xy)
        elif old_valid:
            r_old_off = (p_old - p_old_prev) / p_old_prev - x0
            v_old_off = v_old - y0
            prev_m2_x = m2_x
            prev_m2_y = m2_y
            (
                count,
                mean_dx,
                mean_dy,
                m2_x,
                m2_y,
                c_xy,
            ) = _remove_corr_sample(
                r_old_off, v_old_off, count, mean_dx, mean_dy,
                m2_x, m2_y, c_xy,
            )
            if count <= 1 or (
                m2_x < 0.0
                or m2_y < 0.0
                or (prev_m2_x > 0.0 and m2_x <= 1e-6 * prev_m2_x)
                or (prev_m2_y > 0.0 and m2_y <= 1e-6 * prev_m2_y)
            ):
                (
                    count,
                    x0,
                    y0,
                    mean_dx,
                    mean_dy,
                    m2_x,
                    m2_y,
                    c_xy,
                ) = _recompute_corr_window(price, volume, old_idx + 1, i)
                steps_since_refresh = 0
        elif curr_valid:
            r_curr_off = (p_curr - p_prev) / p_prev - x0
            v_curr_off = v_curr - y0
            steps_since_refresh += 1
            count, mean_dx, mean_dy, m2_x, m2_y, c_xy = _add_corr_sample(
                r_curr_off, v_curr_off, count, mean_dx, mean_dy,
                m2_x, m2_y, c_xy,
            )
            if (
                steps_since_refresh >= refresh_period
                or m2_x < 0.0
                or m2_y < 0.0
            ):
                (
                    count,
                    x0,
                    y0,
                    mean_dx,
                    mean_dy,
                    m2_x,
                    m2_y,
                    c_xy,
                ) = _recompute_corr_window(
                    price, volume, i - window + 1, i
                )
                steps_since_refresh = 0
            if count >= 2 and m2_x > 0.0 and m2_y > 0.0:
                result[i] = _clamped_corr(m2_x, m2_y, c_xy)

    return result
