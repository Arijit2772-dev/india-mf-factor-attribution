"""Tests for the estimator, the return construction and the bootstrap, on synthetic data."""
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

import bootstrap
import common
from common import nw_ols


def test_nw_ols_matches_statsmodels():
    rng = np.random.default_rng(0)
    T = 150
    X = np.column_stack([np.ones(T), rng.normal(size=(T, 4))])
    e = np.convolve(rng.normal(size=T + 2), [1, 0.5, 0.3], "valid")   # autocorrelated errors
    y = X @ np.array([0.002, 1.0, 0.3, -0.2, 0.1]) + 0.01 * e
    b, se, _, r2 = nw_ols(y, X, 3)
    ref = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    np.testing.assert_allclose(b, ref.params, rtol=1e-10)
    np.testing.assert_allclose(se, ref.bse, rtol=1e-8)
    assert r2 == pytest.approx(ref.rsquared)


def test_monthly_returns_month_end_and_gaps(tmp_path, monkeypatch):
    rows = [("A", "2013-01-15", 10), ("A", "2013-01-31", 10.0), ("A", "2013-02-27", 11.0),
            ("A", "2013-02-28", 11.0), ("A", "2013-04-30", 12.1),          # March missing
            ("A", "2013-05-31", 12.1)]
    pd.DataFrame(rows, columns=["code", "date", "nav"]).to_csv(tmp_path / "navs_daily.csv", index=False)
    monkeypatch.setattr(common, "DATA", tmp_path)
    r = common.monthly_returns()["A"]
    assert r[pd.Period("2013-02", "M")] == pytest.approx(0.10)
    assert np.isnan(r[pd.Period("2013-04", "M")])                     # no 2-month return across a gap
    assert r[pd.Period("2013-05", "M")] == pytest.approx(0.0)


def test_bootstrap_imposes_zero_alpha():
    """Funds with a large true alpha: the simulated t-stats must be centred near zero,
    while the actual t-stats are large."""
    rng = np.random.default_rng(1)
    T, N = 155, 20
    months = pd.period_range("2013-02", periods=T, freq="M")
    f = pd.DataFrame(rng.normal(0.01, 0.05, (T, 4)), index=months, columns=["MF", "SMB", "HML", "WML"])
    betas = rng.normal([1, 0.2, 0, -0.1], 0.1, (N, 4))
    ex = pd.DataFrame(0.004 + f.to_numpy() @ betas.T + rng.normal(0, 0.01, (T, N)), index=months)
    monkey_B = bootstrap.B
    bootstrap.B = 200
    try:
        actual, sims = bootstrap.run(["MF", "SMB", "HML", "WML"], f, ex, np.random.default_rng(2))
    finally:
        bootstrap.B = monkey_B
    assert actual.min() > 2
    assert abs(sims.mean()) < 0.15
    assert (np.abs(sims) > 2).mean() < 0.12                           # roughly the nominal 5% (+ small-T bias)
