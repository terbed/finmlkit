import numpy as np
import pandas as pd
import pytest

from finmlkit.feature.core.momentum import rsi_wilder
from finmlkit.feature.kit import Compose, Feature, FeatureKit
from finmlkit.feature.transforms import EWMST, HurstExponent, Return, ReturnT, RSIWilder


def test_rsi_wilder_starts_after_leading_nans():
    rng = np.random.default_rng(3)
    close = 100.0 + np.cumsum(rng.normal(size=80))
    padded = np.concatenate([np.full(5, np.nan), close])

    result = rsi_wilder(padded, 14)

    assert np.isnan(result[:5 + 14]).all()
    np.testing.assert_allclose(result[5:], rsi_wilder(close, 14))


def test_rsi_of_composed_returns_is_not_all_nan():
    rng = np.random.default_rng(4)
    close = 100.0 + np.cumsum(rng.normal(size=120))
    bars = pd.DataFrame({"close": close}, index=pd.date_range("2024-01-01", periods=120, freq="1min"))

    result = Compose(Return(1), RSIWilder(14))(bars)

    assert result.iloc[15:].notna().all()
    assert result.iloc[15:].between(0.0, 100.0).all()


@pytest.mark.parametrize("window", [8, 9])
def test_hurst_rejects_window_that_cannot_estimate_the_largest_lag(window):
    with pytest.raises(ValueError, match="window"):
        HurstExponent(window)


def test_hurst_smallest_window_gives_values():
    rng = np.random.default_rng(5)
    bars = pd.DataFrame({"ret1": rng.normal(size=200)}, index=pd.date_range("2024-01-01", periods=200, freq="1min"))

    assert HurstExponent(10)(bars).notna().any()


LEGACY_CONFIGS = {
    "ReturnT": {"is_log": False, "input_col": "close"},
    "EWMST": {"input_col": "close"},
}


@pytest.mark.parametrize("class_name", LEGACY_CONFIGS)
def test_config_saved_without_dropped_parameter_is_rejected(class_name):
    transform = {"ReturnT": ReturnT(pd.Timedelta(minutes=5)), "EWMST": EWMST(pd.Timedelta(minutes=5), "close")}[class_name]
    config = FeatureKit([Feature(transform)]).to_config()
    config["features"][0]["transform"]["params"] = LEGACY_CONFIGS[class_name]

    with pytest.raises(ValueError, match="0.1.12"):
        FeatureKit.from_dict(config)
