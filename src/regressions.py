"""Per-fund CAPM and Carhart-style 4-factor regressions with Newey-West SEs.

Outputs:
  results/fund_returns_monthly.csv     monthly simple returns (fund x month)
  results/data_checks.csv              NAV/return anomalies flagged for inspection
  results/fund_regressions.csv         one row per fund
  results/category_summary.csv         category-level summary (4-factor)
  results/index_fund_sanity.csv        Nifty 50 index funds only
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from common import (DATA, FACTORS, MIN_MONTHS, NW_LAGS, RESULTS, load_factors,
                    load_universe, monthly_returns, nw_ols)


def data_checks(rets):
    d = pd.read_csv(DATA / "navs_daily.csv", parse_dates=["date"]).sort_values(["code", "date"])
    d = d[(d.date >= "2013-01-01") & (d.date <= "2025-12-31")]
    zero = d[~(d.nav > 0)][["code", "date", "nav"]].assign(check="non-positive/missing NAV (dropped)")
    d = d[d.nav > 0].copy()
    d["ret"] = d.groupby("code").nav.pct_change()
    daily = d[d.ret.abs() > 0.15][["code", "date", "nav", "ret"]].assign(check="daily |ret|>15%")
    m = rets.stack().rename("ret").reset_index()
    m.columns = ["month", "code", "ret"]
    monthly = m[m.ret.abs() > 0.35].assign(check="monthly |ret|>35%")
    miss = rets.isna().sum().rename("missing_months").reset_index()
    miss = miss[miss.missing_months > 0].assign(check="missing months in 2013-02..2025-12")
    return pd.concat([zero, daily, monthly, miss], ignore_index=True)


def main():
    RESULTS.mkdir(exist_ok=True)
    f = load_factors()
    u = load_universe().set_index("code")
    rets = monthly_returns()
    rets.to_csv(RESULTS / "fund_returns_monthly.csv")
    chk = data_checks(rets)
    chk.to_csv(RESULTS / "data_checks.csv", index=False)
    print(f"data checks flagged: {len(chk)} rows")
    if len(chk):
        print(chk.to_string())

    # Nifty 50 proxy: equal-weighted average of the Nifty 50 index-fund returns (net of their small fees)
    idx_codes = u.index[u.category == "Index (Nifty 50)"]
    n50 = rets[idx_codes].mean(axis=1, skipna=False)
    f = f.assign(N50=n50 - f.RF)

    # Pipeline check: each index fund regressed on the average of the OTHER index funds.
    loo = []
    for code in idx_codes:
        others = rets[idx_codes.drop(code)].mean(axis=1) - f.RF
        y = rets[code] - f.RF
        ok = y.notna() & others.notna()
        res = sm.OLS(y[ok].to_numpy(), sm.add_constant(others[ok].to_numpy())).fit(
            cov_type="HAC", cov_kwds={"maxlags": NW_LAGS})
        loo.append(dict(code=code, name=u.loc[code, "name"], n_months=int(ok.sum()),
                        alpha_ann=12 * res.params[0], alpha_t=res.tvalues[0],
                        beta=res.params[1], r2=res.rsquared,
                        tracking_diff_ann=12 * (y[ok] - others[ok]).mean()))
    loo = pd.DataFrame(loo)
    loo.to_csv(RESULTS / "index_fund_pipeline_check.csv", index=False, float_format="%.5f")
    print("\nINDEX FUND vs OTHER INDEX FUNDS (pipeline check)\n", loo.drop(columns="name").round(4).to_string())

    rows = []
    for code in u.index:
        r = rets[code].dropna()
        idx = r.index.intersection(f.index)
        if len(idx) < MIN_MONTHS:
            print(f"skip {code}: {len(idx)} months")
            continue
        y = (r.loc[idx] - f.loc[idx, "RF"]).to_numpy()
        row = dict(code=code, name=u.loc[code, "name"], category=u.loc[code, "category"],
                   n_months=len(idx), start=str(idx.min()), end=str(idx.max()),
                   ann_ret=(1 + r.loc[idx]).prod() ** (12 / len(idx)) - 1,
                   ann_excess_mean=12 * y.mean())
        models = [("capm", ["MF"]), ("ff4", FACTORS)]
        if u.loc[code, "category"] != "Index (Nifty 50)":
            models.append(("n50ff4", ["N50", "SMB", "HML", "WML"]))   # robustness: Nifty 50 as market
        for label, cols in models:
            X = sm.add_constant(f.loc[idx, cols].to_numpy())
            res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": NW_LAGS})
            # cross-check the numpy implementation used by the bootstrap
            b, se, _, r2 = nw_ols(y, X)
            assert np.allclose(b, res.params) and np.allclose(se, res.bse, rtol=1e-6), code
            row[f"{label}_alpha_ann"] = 12 * res.params[0]
            row[f"{label}_alpha_t"] = res.tvalues[0]
            for j, c in enumerate(cols, start=1):
                row[f"{label}_{c}"] = res.params[j]
                row[f"{label}_{c}_t"] = res.tvalues[j]
            row[f"{label}_r2"] = res.rsquared
            row[f"{label}_resid_vol_ann"] = np.std(res.resid, ddof=len(cols) + 1) * np.sqrt(12)
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "fund_regressions.csv", index=False, float_format="%.6f")
    print(f"funds regressed: {len(out)}")

    idx_f = out[out.category == "Index (Nifty 50)"]
    cols = ["name", "n_months", "capm_alpha_ann", "capm_alpha_t", "capm_MF", "capm_r2",
            "ff4_alpha_ann", "ff4_MF", "ff4_SMB", "ff4_HML", "ff4_WML", "ff4_r2"]
    idx_f[cols].to_csv(RESULTS / "index_fund_sanity.csv", index=False, float_format="%.4f")
    print("\nINDEX FUND SANITY\n", idx_f[cols].round(4).to_string())

    g = out.groupby("category")
    summ = pd.DataFrame({
        "n_funds": g.size(),
        "median_capm_alpha_ann_pct": 100 * g.capm_alpha_ann.median(),
        "median_ff4_alpha_ann_pct": 100 * g.ff4_alpha_ann.median(),
        "n_ff4_t_gt_2": g.ff4_alpha_t.apply(lambda s: (s > 2).sum()),
        "n_ff4_t_lt_-2": g.ff4_alpha_t.apply(lambda s: (s < -2).sum()),
        "share_ff4_t_gt_2": g.ff4_alpha_t.apply(lambda s: (s > 2).mean()),
        "share_ff4_t_lt_-2": g.ff4_alpha_t.apply(lambda s: (s < -2).mean()),
        "mean_MF": g.ff4_MF.mean(), "mean_SMB": g.ff4_SMB.mean(),
        "mean_HML": g.ff4_HML.mean(), "mean_WML": g.ff4_WML.mean(),
        "share_WML_t_gt_2": g.ff4_WML_t.apply(lambda s: (s > 2).mean()),
        "median_capm_r2": g.capm_r2.median(), "median_ff4_r2": g.ff4_r2.median(),
        "median_n50ff4_alpha_ann_pct": 100 * g.n50ff4_alpha_ann.median(),
        "n_n50ff4_t_gt_2": g.n50ff4_alpha_t.apply(lambda s: (s > 2).sum()),
        "n_n50ff4_t_lt_-2": g.n50ff4_alpha_t.apply(lambda s: (s < -2).sum()),
        "mean_n50ff4_SMB": g.n50ff4_SMB.mean(),
        "median_n50ff4_r2": g.n50ff4_r2.median(),
    })
    act = out[out.category != "Index (Nifty 50)"]
    summ.loc["All active"] = [len(act), 100 * act.capm_alpha_ann.median(), 100 * act.ff4_alpha_ann.median(),
                              (act.ff4_alpha_t > 2).sum(), (act.ff4_alpha_t < -2).sum(),
                              (act.ff4_alpha_t > 2).mean(), (act.ff4_alpha_t < -2).mean(),
                              act.ff4_MF.mean(), act.ff4_SMB.mean(), act.ff4_HML.mean(), act.ff4_WML.mean(),
                              (act.ff4_WML_t > 2).mean(), act.capm_r2.median(), act.ff4_r2.median(),
                              100 * act.n50ff4_alpha_ann.median(), (act.n50ff4_alpha_t > 2).sum(),
                              (act.n50ff4_alpha_t < -2).sum(), act.n50ff4_SMB.mean(), act.n50ff4_r2.median()]
    order = ["Large Cap", "Flexi Cap", "ELSS", "Mid Cap", "Small Cap", "All active", "Index (Nifty 50)"]
    summ = summ.loc[order]
    summ.to_csv(RESULTS / "category_summary.csv", float_format="%.4f")
    pd.set_option("display.width", 250)
    print("\nCATEGORY SUMMARY\n", summ.round(3).to_string())
    print(f"\nactive funds with capm t>2: {(act.capm_alpha_t > 2).sum()}, t<-2: {(act.capm_alpha_t < -2).sum()}")


if __name__ == "__main__":
    main()
