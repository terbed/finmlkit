import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from finmlkit.feature.kit import Compose, Feature, FeatureKit
from finmlkit.feature.transforms import (
    SMA, CandleShape, ExternalFunction, Identity,
    PriceVolumeCorrelation, Return, RSIWilder,
)


@pytest.fixture
def df():
    n = 300
    rng = np.random.default_rng(0)
    close = 100 + rng.normal(0, 1, n).cumsum()
    return pd.DataFrame(
        {
            "open": close + 0.1,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "vwap": close + 0.05,
            "volume": rng.uniform(1, 9, n),
            "volume_buy": rng.uniform(1, 5, n),
        },
        index=pd.date_range("2024-01-01", periods=n, freq="1min"),
    )


SAME_NAME_PAIRS = {
    "input_cols": lambda: (
        Feature(PriceVolumeCorrelation(8)),
        Feature(PriceVolumeCorrelation(8, ["close", "volume_buy"])),
    ),
    "external_input": lambda: (
        Feature(ExternalFunction("numpy.log", "close")),
        Feature(ExternalFunction("numpy.log", "volume")),
    ),
    "external_lambda": lambda: (
        Feature(ExternalFunction(lambda x: x + 1, "close")),
        Feature(ExternalFunction(lambda x: x + 2, "close")),
    ),
    "apply": lambda: (
        Feature(Identity("close")).apply(lambda x: x + 1, suffix="f"),
        Feature(Identity("close")).apply(lambda x: x + 2, suffix="f"),
    ),
    "compose_step": lambda: (
        Feature(Compose(Return(1), ExternalFunction(lambda x: x + 1, "x", "f"))),
        Feature(Compose(Return(1), ExternalFunction(lambda x: x + 2, "x", "f"))),
    ),
}


@pytest.mark.parametrize("make_pair", SAME_NAME_PAIRS.values(), ids=SAME_NAME_PAIRS)
def test_features_sharing_an_output_name_keep_their_own_values(df, make_pair):
    a, b = make_pair()
    assert a.name == b.name
    expected_a, expected_b = a(df), b(df)
    diff = b - a
    expected_diff = expected_b - expected_a
    assert expected_diff.abs().sum() > 0
    a.name, b.name, diff.name = "A", "B", "diff"

    out = FeatureKit([a, b, diff]).build(df)

    pd.testing.assert_series_equal(out["A"], expected_a, check_names=False)
    pd.testing.assert_series_equal(out["B"], expected_b, check_names=False)
    pd.testing.assert_series_equal(out["diff"], expected_diff, check_names=False)


def counting(calls):
    def double(x):
        calls.append(1)
        return x * 2

    return double


def test_equivalent_computations_are_reused_within_a_build(df):
    calls = []
    double = counting(calls)
    first = Feature(ExternalFunction(double, "close", "doubled"))
    second = Feature(ExternalFunction(double, "close", "doubled"))
    FeatureKit([first, second, first + 1, first.lag(1), second / first]).build(df)
    assert len(calls) == 1


def test_applied_function_is_reused_by_dependent_expressions(df):
    calls = []
    doubled = Feature(Identity("close")).apply(counting(calls))
    FeatureKit([doubled, doubled + 1, doubled.lag(1)]).build(df)
    assert len(calls) == 1


def test_columns_supplied_by_the_caller_are_reused(df):
    df["close_ret5"] = 7.0
    ret = Feature(Return(5))
    out = FeatureKit([ret, ret + 1]).build(df)
    assert (out["close_ret5"] == 7.0).all()
    assert (out[(ret + 1).name] == 8.0).all()


@pytest.mark.parametrize("backend", ["pd", "nb"])
def test_compose_feeds_previous_output_not_raw_column(df, backend):
    returns = Return(1)(df).to_frame("close")
    for step in (SMA(10, "close"), RSIWilder(14)):
        out = Compose(Return(1), step)(df, backend=backend)
        pd.testing.assert_series_equal(out, step(returns, backend=backend), check_names=False)


def test_compose_ignores_unrelated_columns_and_kit_order(df):
    composed = Feature(Compose(Return(1), SMA(5, "ret")))
    expected = Return(1)(df).rolling(5).mean().to_numpy()
    df["ret1"] = 1.0
    df["sma5"] = 2.0
    other = Feature(ExternalFunction("numpy.log", "close", "ret"))
    for features in ([composed, other], [other, composed]):
        out = FeatureKit(features).build(df, backend="pd")
        np.testing.assert_allclose(out[composed.name], expected)


def test_compose_reuses_unambiguously_named_steps(df):
    pipeline = Compose(Return(1), SMA(5, "x"), SMA(3, "x"))

    df["close_ret1"] = np.arange(len(df), dtype=float)
    out = pipeline(df, backend="pd")
    np.testing.assert_allclose(out, df["close_ret1"].rolling(5).mean().rolling(3).mean())

    df["close_ret1_sma5"] = np.arange(len(df), dtype=float) ** 2
    out = pipeline(df, backend="pd")
    np.testing.assert_allclose(out, df["close_ret1_sma5"].rolling(3).mean())


def test_custom_names_apply_to_multi_output_features(df):
    shape = Feature(CandleShape())
    shape.name = ["a", "b", "c", "d"]
    dependent = Feature(SMA(3, "body_ratio"))
    out = FeatureKit([shape, dependent]).build(df)
    assert list(out.columns) == ["a", "b", "c", "d", dependent.name]
    for name, expected in zip("abcd", CandleShape()(df)):
        pd.testing.assert_series_equal(out[name], expected, check_names=False)


TOPO_SCRIPT = """
import json
import numpy as np, pandas as pd
from finmlkit.feature.kit import Feature, FeatureKit
from finmlkit.feature.transforms import SMA, CandleShape, Return

close = np.arange(50.0) + 100
df = pd.DataFrame(
    dict(open=close, high=close + 1, low=close - 1, close=close + 0.5, vwap=close),
    index=pd.date_range("2024-01-01", periods=50, freq="1min"),
)
def columns(*features):
    return list(FeatureKit(list(features)).build(df, backend="pd", order="topo").columns)

renamed = Feature(Return(1))
renamed.name = "r1"
print(json.dumps([
    columns(*[Feature(SMA(k, "close")) for k in (3, 5, 8, 13)]),
    columns(Feature(SMA(3, "body_ratio")), Feature(CandleShape()), Feature(SMA(5, "close"))),
    columns(Feature(SMA(3, "close_ret1")), renamed),
]))
"""


@pytest.mark.parametrize("seed", ["0", "1", "2", "3"])
def test_topological_build_is_complete_and_independent_of_hash_seed(seed):
    result = subprocess.run(
        [sys.executable, "-c", TOPO_SCRIPT],
        env={**os.environ, "PYTHONHASHSEED": seed},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.splitlines()[-1]) == [
        ["close_sma3", "close_sma5", "close_sma8", "close_sma13"],
        ["wick_up_ratio", "wick_dn_ratio", "body_ratio", "vwap_drift", "body_ratio_sma3", "close_sma5"],
        ["r1", "close_ret1_sma3"],
    ]


def test_topological_order_keeps_a_valid_definition_order():
    features = [Feature(Return(1)), Feature(SMA(3, "close_ret1")), Feature(SMA(5, "close"))]
    assert FeatureKit(features).topological_order() == [f.name for f in features]
