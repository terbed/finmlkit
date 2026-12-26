import numpy as np
import pandas as pd
import pytest

from finmlkit.feature.kit import Feature, FeatureKit
from finmlkit.feature.transforms import (
    Identity,
    ApproximateEntropy,
    BarRate,
    BollingerPercentB,
    CUSUMTest,
    ExternalFunction,
    PriceVolumeCorrelation,
    RealizedVolatility,
    Return,
    ReturnT,
    VarianceRatio14,
    VWAPDistance,
    ZScore,
)


def _names(transform):
    name = transform.output_name
    return [name] if isinstance(name, str) else list(name)


VARIANTS = {
    "Return.is_log": (lambda: Return(5), lambda: Return(5, is_log=True), ["close_ret5"]),
    "ReturnT.is_log": (
        lambda: ReturnT(pd.Timedelta(minutes=5)),
        lambda: ReturnT(pd.Timedelta(minutes=5), is_log=True),
        ["close_ret300.0s"],
    ),
    "VWAPDistance.is_log": (lambda: VWAPDistance(5), lambda: VWAPDistance(5, is_log=True), ["vwapd5"]),
    "ZScore.ddof": (lambda: ZScore(5, "close"), lambda: ZScore(5, "close", ddof=1), ["close_z5"]),
    "RealizedVolatility.is_sample": (
        lambda: RealizedVolatility(9),
        lambda: RealizedVolatility(9, is_sample=True),
        ["ret_rv9"],
    ),
    "BollingerPercentB.num_std": (
        lambda: BollingerPercentB(20),
        lambda: BollingerPercentB(20, num_std=1.5),
        ["close_bollb20"],
    ),
    "VarianceRatio14.ret_type": (
        lambda: VarianceRatio14(32),
        lambda: VarianceRatio14(32, ret_type="simple"),
        ["close_var_ratio_1_4_32"],
    ),
    "VarianceRatio14.ddof": (
        lambda: VarianceRatio14(32),
        lambda: VarianceRatio14(32, ddof=1),
        ["close_var_ratio_1_4_32"],
    ),
    "ApproximateEntropy.m": (
        lambda: ApproximateEntropy(24),
        lambda: ApproximateEntropy(24, m=3),
        ["ret1_apen24"],
    ),
    "ApproximateEntropy.tolerance": (
        lambda: ApproximateEntropy(24),
        lambda: ApproximateEntropy(24, tolerance=0.5),
        ["ret1_apen24"],
    ),
    "CUSUMTest.warmup_period": (
        lambda: CUSUMTest(50),
        lambda: CUSUMTest(50, warmup_period=10),
        None,
    ),
    "CUSUMTest.max_age": (
        lambda: CUSUMTest(50),
        lambda: CUSUMTest(50, max_age=288),
        None,
    ),
}


@pytest.mark.parametrize("case", VARIANTS)
def test_non_default_parameter_changes_output_name(case):
    default, variant, default_names = VARIANTS[case]

    assert not set(_names(default())) & set(_names(variant()))
    if default_names is not None:
        assert _names(default()) == default_names


def test_bar_rate_name_contains_window():
    five = BarRate(pd.Timedelta(minutes=5))
    sixty = BarRate(pd.Timedelta(minutes=60))

    assert five.output_name == "close_bars_per_hour_5m"
    assert sixty.output_name == "close_bars_per_hour_60m"


@pytest.fixture
def bars():
    rng = np.random.default_rng(7)
    n = 120
    close = 100.0 + np.cumsum(rng.normal(size=n))
    return pd.DataFrame(
        {
            "close": close,
            "volume": rng.uniform(1.0, 10.0, n),
            "volume_buy": rng.uniform(1.0, 5.0, n),
        },
        index=pd.date_range("2024-01-01", periods=n, freq="1min"),
    )


CLASHING = {
    "external_function_inputs": lambda: (
        Feature(ExternalFunction("numpy.log", "close")),
        Feature(ExternalFunction("numpy.log", "volume")),
    ),
    "miso_input_cols": lambda: (
        Feature(PriceVolumeCorrelation(8)),
        Feature(PriceVolumeCorrelation(8, input_cols=["close", "volume_buy"])),
    ),
}


@pytest.mark.parametrize("case", CLASHING)
def test_kit_rejects_different_features_writing_one_column(case, bars):
    first, second = CLASHING[case]()
    assert first.name == second.name

    with pytest.raises(ValueError, match=str(first.name)):
        FeatureKit([first, second]).build(bars)


@pytest.mark.parametrize("case", CLASHING)
def test_kit_builds_clashing_features_once_renamed(case, bars):
    first, second = CLASHING[case]()
    second.name = "renamed"

    out = FeatureKit([first, second]).build(bars)

    pd.testing.assert_series_equal(out[first.name], first(bars), check_names=False)
    pd.testing.assert_series_equal(out["renamed"], second(bars), check_names=False)


def test_kit_accepts_the_same_feature_twice(bars):
    out = FeatureKit([Feature(Return(5)), Feature(Return(5))]).build(bars)

    assert list(out.columns) == ["close_ret5"]



def test_kit_accepts_separately_built_identical_expressions(bars):
    first = Feature(Identity("close")).ema(10)
    second = Feature(Identity("close")).ema(10)

    out = FeatureKit([first, second]).build(bars)

    assert list(out.columns) == [first.name]
