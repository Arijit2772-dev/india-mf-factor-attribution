"""Does the 4-factor model give 'alpha' to a passive mid-cap or small-cap index fund?

If a Nifty Midcap 150 / Smallcap 250 index fund (no stock picking) also shows a large
positive 4-factor alpha, then part of the active mid/small-cap 'alpha' is a premium that
the IIMA factors do not capture, not manager skill.

The oldest such index funds (Motilal Oswal) start Sep 2019, so the window is
2019-10 to 2025-12. Active mid/small-cap funds are re-estimated on the same window.
"""
import json

import pandas as pd
import statsmodels.api as sm

from common import DATA, FACTORS, NW_LAGS, RESULTS, load_factors, load_universe, monthly_returns

PASSIVE = {147622: "Motilal Oswal Nifty Midcap 150 Index Fund (Direct, Growth)",
           147623: "Motilal Oswal Nifty Smallcap 250 Index Fund (Direct, Growth)"}
WINDOW = (pd.Period("2019-10", "M"), pd.Period("2025-12", "M"))


def passive_returns():
    out = {}
    for code in PASSIVE:
        d = json.loads((DATA / "raw" / "navs" / f"{code}.json").read_text())
        df = pd.DataFrame(d["data"])
        df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y")
        df["nav"] = pd.to_numeric(df["nav"], errors="coerce")
        df = df[df.nav > 0].sort_values("date")
        me = df.groupby(df.date.dt.to_period("M")).nav.last()
        me = me.reindex(pd.period_range(me.index.min(), me.index.max(), freq="M"))
        out[code] = me / me.shift(1) - 1
    return pd.DataFrame(out)


def fit(y, X):
    res = sm.OLS(y.to_numpy(), sm.add_constant(X.to_numpy())).fit(
        cov_type="HAC", cov_kwds={"maxlags": NW_LAGS})
    return dict(alpha_ann=12 * res.params[0], alpha_t=res.tvalues[0],
                **{c: res.params[i + 1] for i, c in enumerate(X.columns)}, r2=res.rsquared)


def main():
    f = load_factors().loc[WINDOW[0]:WINDOW[1]]
    p = passive_returns().loc[WINDOW[0]:WINDOW[1]]
    u = load_universe().set_index("code")
    a = monthly_returns().loc[WINDOW[0]:WINDOW[1]]
    rows = []
    for code, name in PASSIVE.items():
        y = p[code] - f.RF
        assert y.notna().all()
        rows.append(dict(group="passive", code=code, name=name, n_months=len(y), **fit(y, f[FACTORS])))
    for code in u.index[u.category.isin(["Mid Cap", "Small Cap"])]:
        y = a[code] - f.RF
        if y.isna().any():
            continue
        rows.append(dict(group=f"active {u.loc[code, 'category']}", code=code, name=u.loc[code, "name"],
                         n_months=len(y), **fit(y, f[FACTORS])))
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "passive_benchmark_check.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print(out[out.group == "passive"].drop(columns="name").round(3).to_string())
    g = out[out.group != "passive"].groupby("group")
    print(pd.DataFrame({"n": g.size(), "median_alpha_ann": g.alpha_ann.median(),
                        "n_t_gt_2": g.alpha_t.apply(lambda s: (s > 2).sum()),
                        "mean_SMB": g.SMB.mean()}).round(3).to_string())
    # active minus passive (same category) alpha
    for cat, pc in [("Mid Cap", 147622), ("Small Cap", 147623)]:
        pa = out.loc[out.code == pc, "alpha_ann"].item()
        act = out[out.group == f"active {cat}"]
        print(f"{cat}: passive alpha {pa:.4f}; active median {act.alpha_ann.median():.4f}; "
              f"active funds beating passive alpha: {(act.alpha_ann > pa).sum()}/{len(act)}")


if __name__ == "__main__":
    main()
