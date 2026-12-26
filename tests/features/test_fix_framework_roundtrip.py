import datetime
import inspect
import json

import numpy as np
import pandas as pd
import pytest

import finmlkit.feature.transforms as transforms_module
from finmlkit.feature.base import BaseTransform, SISOTransform
from finmlkit.feature.kit import Feature, FeatureKit
from finmlkit.feature.transforms import *

UNAVAILABLE = {"ApproximateEntropy"}  # needs the optional antropy package

TRANSFORMS = [
    Identity("volume"),
    Lag(3, "volume"),
    ReturnT(pd.Timedelta("5min"), True, "volume"),
    Return(5, "volume", True),
    ROC(5, "volume"),
    PctChange(5, "volume"),
    RSIWilder(10, "volume"),
    StochK(5, ["high", "low", "open"]),
    EWMST(pd.Timedelta("5min"), "ret"),
    ZScore(5, "close", 1),
    BurstRatio(5, "volume"),
    VWAPDistance(5, True, ["open", "volume_buy"]),
    TimeCues("volume"),
    RealizedVolatility(5, True, "ret1"),
    BollingerPercentB(20, 1.0, "volume"),
    ParkinsonRange(["high", "close"]),
    SMA(5, "close"),
    EWMA(5, "close"),
    FlowAcceleration(20, 5, "volume_buy"),
    CUSUMTest(40, 25, 20, "open"),
    ATR(5, True, True, ["high", "low", "open"]),
    PriceVolumeCorrelation(9, ["close", "volume_buy"]),
    VPIN(9, ["volume_sell", "volume"]),
    VarianceRatio14(40, "open", "simple", 1),
    KurtosisTransform(9, "ret"),
    TrendSlope(9, "volume"),
    ADX(9, ["high", "low", "open"]),
    MeanReversionZScore(9, "volume"),
    DailyGap("volume"),
    ORBBreak(["high", "low", "open"]),
    BarRate(pd.Timedelta("30min"), "volume"),
    CandleShape(["close", "high", "low", "open", "vwap"]),
    HurstExponent(20, "ret"),
    BarDurationEWMA(9, "volume"),
    BarDuration(3, "volume"),
    BiPowerVariation(9, "ret"),
    DirRunLen("ret"),
    ExternalFunction("numpy.power", "close", "squared", args=[np.int64(2)], pass_numpy=True),
]


@pytest.fixture(scope="module")
def df():
    n = 300
    rng = np.random.default_rng(0)
    gaps = rng.integers(20, 100, n).cumsum()
    close = 100 + rng.normal(0, 1, n).cumsum()
    out = pd.DataFrame(
        {
            "open": close + rng.normal(0, 0.3, n),
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "vwap": close + 0.05,
            "volume": rng.uniform(1, 9, n),
            "volume_buy": rng.uniform(1, 5, n),
            "volume_sell": rng.uniform(1, 5, n),
        },
        index=pd.Timestamp("2024-01-01 22:00") + pd.to_timedelta(gaps, unit="s"),
    )
    out["ret"] = out["close"].pct_change()
    out["ret1"] = out["open"].pct_change()
    return out


def reload(kit):
    return FeatureKit.from_dict(json.loads(json.dumps(kit.to_config())))


def test_every_transform_class_is_covered():
    concrete = {
        name
        for name, cls in vars(transforms_module).items()
        if inspect.isclass(cls)
        and issubclass(cls, BaseTransform)
        and not inspect.isabstract(cls)
        and cls.__module__ == transforms_module.__name__
    }
    assert concrete - UNAVAILABLE == {type(t).__name__ for t in TRANSFORMS}


@pytest.mark.parametrize("transform", TRANSFORMS, ids=lambda t: type(t).__name__)
def test_transform_roundtrip_is_identical(df, transform):
    kit = FeatureKit([Feature(transform)])
    pd.testing.assert_frame_equal(reload(kit).build(df), kit.build(df))


@pytest.mark.parametrize(
    "transform",
    [SMA(np.int64(5), "close"), ReturnT(datetime.timedelta(minutes=5))],
    ids=["numpy_scalar", "datetime_timedelta"],
)
def test_parameter_types_survive_roundtrip(df, transform):
    kit = FeatureKit([Feature(transform)])
    pd.testing.assert_frame_equal(reload(kit).build(df), kit.build(df))


@pytest.mark.parametrize("adjust, name", [(True, "close_ema50"), (False, "close_ema50_noadj")])
def test_ema_adjust_survives_roundtrip(df, adjust, name):
    kit = FeatureKit([Feature(Identity("close")).ema(50, adjust=adjust)])
    out = reload(kit).build(df)
    expected = df["close"].ewm(span=50, adjust=adjust).mean()
    pd.testing.assert_series_equal(out[name], expected, check_names=False)


class Scaled(SISOTransform):
    def __init__(self, factor, input_col="close"):
        super().__init__(input_col, "scaled")
        self._hidden = factor

    def _pd(self, x):
        return (x[self.requires[0]] * self._hidden).rename(self.output_name)

    _nb = _pd


def test_uncapturable_parameter_raises_on_save():
    with pytest.raises(ValueError, match="factor"):
        FeatureKit([Feature(Scaled(2.0))]).to_config()


def test_unserializable_parameter_raises_on_save():
    transform = ExternalFunction("numpy.add", "close", "shifted", args=[np.arange(3)])
    with pytest.raises(TypeError, match="ndarray"):
        FeatureKit([Feature(transform)]).to_config()


def test_config_missing_required_parameter_raises_on_load():
    cfg = FeatureKit([Feature(SMA(5, "close"))]).to_config()
    cfg["features"][0]["transform"]["params"].pop("window", None)
    with pytest.raises(TypeError, match="window"):
        FeatureKit.from_dict(cfg)


def test_pct_change_backends_share_output_name(df):
    transform = PctChange(5)
    assert transform(df, backend="pd").name == transform(df, backend="nb").name == "close_pctc5"


@pytest.mark.parametrize("unit", ["us", "ms", "s"])
@pytest.mark.parametrize(
    "transform",
    [ReturnT(pd.Timedelta("5min")), EWMST(pd.Timedelta("5min"), "close"), TimeCues()],
    ids=lambda t: type(t).__name__,
)
def test_index_resolution_does_not_change_values(df, transform, unit):
    coarse = df.set_axis(df.index.as_unit(unit))
    kit = FeatureKit([Feature(transform)])
    np.testing.assert_array_equal(kit.build(coarse).to_numpy(), kit.build(df).to_numpy())
