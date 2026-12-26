import numpy as np
import pytest

from finmlkit.feature.core.trend import adx_core


@pytest.mark.parametrize("column", [0, 1, 2])
@pytest.mark.parametrize("nan_bar", [0, 4, 60])
def test_adx_restarts_after_nan(column, nan_bar):
    rng = np.random.default_rng(0)
    close = 100.0 + np.cumsum(rng.normal(size=150))
    bars = [close + rng.uniform(0.1, 1.0, 150), close - rng.uniform(0.1, 1.0, 150), close]
    length, restart = 7, nan_bar + 1
    before = adx_core(*[b[:nan_bar] for b in bars], length)
    after = adx_core(*[b[restart:] for b in bars], length)
    bars[column] = bars[column].copy()
    bars[column][nan_bar] = np.nan

    result = adx_core(*bars, length)

    first_valid = restart + 2 * length - 1
    np.testing.assert_allclose(result[:nan_bar], before)
    assert np.isnan(result[nan_bar:first_valid]).all()
    np.testing.assert_allclose(result[first_valid:], after[2 * length - 1:])
