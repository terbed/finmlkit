import numpy as np

from finmlkit.feature.core.structural_break.cusum import cusum_test_last


def test_cusum_considers_previous_observation_as_reference():
    returns = np.random.default_rng(0).normal(0, 0.001, 51)
    returns[-1] = 0.01
    y = np.cumsum(np.r_[0.0, returns])
    t = len(y) - 1

    n = np.arange(1, t)
    sigma = np.sqrt(np.sum(returns ** 2) / (t - 1))
    statistics = (y[t] - y[n]) / (sigma * np.sqrt(t - n))
    sup = statistics.argmax()
    assert n[sup] == t - 1

    up, _, critical_up, _ = cusum_test_last(100.0 * np.exp(y))
    np.testing.assert_allclose([up, critical_up], [statistics[sup], np.sqrt(4.6 + np.log(t - n[sup]))])
