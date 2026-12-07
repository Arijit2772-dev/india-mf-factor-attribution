"""False-discovery check: how many |t(alpha)| > 2 would luck alone produce?

1. Normal benchmark: under H0 (all alphas zero, t ~ N(0,1)), E[#t>2] = N * P(Z>2) = N * 0.02275.
2. Bootstrap in the spirit of Fama & French (2010), simplified:
   - For each active fund, subtract its estimated alpha from its excess returns, so the
     true alpha is exactly zero but betas and residuals are kept.
   - Draw 155 calendar months with replacement (the same draw for every fund, which keeps
     the cross-fund correlation of residuals and the factor realisations).
   - Re-estimate each fund's regression on the drawn months and record t(alpha)
     (Newey-West, 3 lags, same estimator as for the real data).
   - Repeat B times. Compare the actual cross-section of t-stats to the simulated ones.
Run for the main 4-factor model (IIMA MF) and the Nifty-50-as-market robustness model.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from common import NW_LAGS, RESULTS, load_factors, load_universe, monthly_returns, nw_ols

B = 2000
SEED = 20251231
PCTS = [1, 5, 10, 25, 50, 75, 90, 95, 99]


def build_panel():
    f = load_factors()
    u = load_universe().set_index("code")
    rets = monthly_returns()
    idx_codes = u.index[u.category == "Index (Nifty 50)"]
    f = f.assign(N50=rets[idx_codes].mean(axis=1, skipna=False) - f.RF)
    active = u.index[u.category != "Index (Nifty 50)"]
    excess = rets[active].sub(f.RF, axis=0)
    return f, excess


def run(model_cols, f, excess, rng):
    T = len(f)
    X_full = np.column_stack([np.ones(T), f[model_cols].to_numpy()])
    Y = excess.to_numpy()
    actual_t, y0 = [], []
    for j in range(Y.shape[1]):
        ok = ~np.isnan(Y[:, j])
        b, se, _, _ = nw_ols(Y[ok, j], X_full[ok], NW_LAGS)
        actual_t.append(b[0] / se[0])
        z = np.full(T, np.nan)
        z[ok] = Y[ok, j] - b[0]          # impose zero alpha
        y0.append(z)
    actual_t = np.array(actual_t)
    Y0 = np.column_stack(y0)

    sims = np.empty((B, Y.shape[1]))
    for bi in range(B):
        s = rng.integers(0, T, T)
        Xs, Ys = X_full[s], Y0[s]
        for j in range(Ys.shape[1]):
            ok = ~np.isnan(Ys[:, j])
            b, se, _, _ = nw_ols(Ys[ok, j], Xs[ok], NW_LAGS)
            sims[bi, j] = b[0] / se[0]
    return actual_t, sims


def main():
    f, excess = build_panel()
    N = excess.shape[1]
    rng = np.random.default_rng(SEED)
    rows, pct_rows, pooled = [], [], {}
    for label, cols in [("ff4", ["MF", "SMB", "HML", "WML"]), ("n50ff4", ["N50", "SMB", "HML", "WML"])]:
        actual, sims = run(cols, f, excess, rng)
        pooled[label] = (actual, sims)
        n_pos, n_neg = (sims > 2).sum(1), (sims < -2).sum(1)
        a_pos, a_neg = int((actual > 2).sum()), int((actual < -2).sum())
        rows.append(dict(model=label, n_funds=N, B=B,
                         actual_t_gt_2=a_pos, normal_expected_t_gt_2=N * norm.sf(2),
                         boot_mean_t_gt_2=n_pos.mean(), boot_p95_t_gt_2=np.percentile(n_pos, 95),
                         p_value_t_gt_2=(n_pos >= a_pos).mean(),
                         actual_t_lt_m2=a_neg, normal_expected_t_lt_m2=N * norm.cdf(-2),
                         boot_mean_t_lt_m2=n_neg.mean(),
                         p_value_t_lt_m2=(n_neg >= a_neg).mean()))
        sim_pct = np.percentile(sims, PCTS, axis=1)          # (len(PCTS), B)
        act_pct = np.percentile(actual, PCTS)
        for p, a, sp in zip(PCTS, act_pct, sim_pct):
            pct_rows.append(dict(model=label, percentile=p, actual_t=a, sim_mean_t=sp.mean(),
                                 share_sims_below_actual=(sp < a).mean()))
    summary = pd.DataFrame(rows)
    pct = pd.DataFrame(pct_rows)
    summary.to_csv(RESULTS / "false_discovery_summary.csv", index=False, float_format="%.4f")
    pct.to_csv(RESULTS / "bootstrap_percentiles.csv", index=False, float_format="%.4f")
    np.savez_compressed(RESULTS / "bootstrap_tstats.npz",
                        **{f"{k}_actual": v[0] for k, v in pooled.items()},
                        **{f"{k}_sims": v[1] for k, v in pooled.items()})
    pd.set_option("display.width", 250)
    print(summary.round(3).to_string())
    print(pct.round(3).to_string())


if __name__ == "__main__":
    main()
