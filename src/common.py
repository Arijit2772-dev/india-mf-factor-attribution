"""Shared helpers: data loading, monthly returns, Newey-West OLS."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"

START = pd.Period("2013-02", "M")   # first monthly return (needs Jan-2013 month-end NAV)
END = pd.Period("2025-12", "M")     # IIMA factor data end
MIN_MONTHS = 120
FACTORS = ["MF", "SMB", "HML", "WML"]
NW_LAGS = 3


def load_factors():
    f = pd.read_csv(DATA / "raw" / "iima_ff4_monthly.csv", na_values="NA")
    f["month"] = pd.PeriodIndex(f["Date"], freq="M")
    f = f.set_index("month")[["MF", "SMB", "HML", "WML", "RF"]] / 100.0  # percent -> decimal
    return f.loc[START:END]


def load_universe():
    return pd.read_csv(DATA / "fund_universe.csv")


def monthly_returns():
    """Month-end NAV = last NAV published in the calendar month; return = NAV_t/NAV_{t-1} - 1."""
    d = pd.read_csv(DATA / "navs_daily.csv", parse_dates=["date"])
    d = d[d.nav > 0].dropna(subset=["nav"])
    d["month"] = d.date.dt.to_period("M")
    me = d.sort_values("date").groupby(["code", "month"]).nav.last().unstack("code")
    # require consecutive month-ends: a missing month gives NaN rather than a 2-month return
    me = me.reindex(pd.period_range(me.index.min(), me.index.max(), freq="M"))
    r = me / me.shift(1) - 1
    return r.loc[START:END]


def nw_ols(y, X, lags=NW_LAGS):
    """OLS with Newey-West (Bartlett) HAC covariance.
    Matches statsmodels OLS.fit(cov_type='HAC', cov_kwds={'maxlags': lags}) (no small-sample df correction).
    X must include the constant column. Returns (beta, se, resid, r2)."""
    n = X.shape[0]
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    u = X * e[:, None]
    S = u.T @ u
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        G = u[L:].T @ u[:-L]
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    return b, np.sqrt(np.diag(V)), e, r2
