"""Does alpha persist? (Carhart 1997 style, on Indian active equity funds.)

At each December from 2015 to 2024:
  1. estimate each active fund's 4-factor alpha over the previous 36 months;
  2. sort funds into quintiles by that alpha (two versions: across all funds, and
     "category-neutral", by alpha minus the median alpha of the fund's SEBI category,
     so a small-cap tilt the factors miss does not pass for skill);
  3. hold each quintile equal-weighted for the next 12 months.
The post-ranking monthly returns (Jan-2016 .. Dec-2025, 120 months) are then regressed
on the same 4 factors (Newey-West, 3 lags). If past alpha is skill, Q5 (top) should keep a
higher alpha than Q1 (bottom). Only information up to each ranking date is used.

Writes results/alpha_persistence.csv and results/alpha_persistence_rank_corr.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import FACTORS, NW_LAGS, RESULTS, load_factors, load_universe, monthly_returns, nw_ols

WINDOW = 36
NQ = 5


def alpha(y, X):
    b, se, _, _ = nw_ols(y, X, NW_LAGS)
    return b[0], b[0] / se[0]


def main():
    f = load_factors()
    u = load_universe().set_index("code")
    rets = monthly_returns()
    active = u.index[u.category != "Index (Nifty 50)"]
    ex = rets[active].sub(f.RF, axis=0)
    Xall = np.column_stack([np.ones(len(f)), f[FACTORS].to_numpy()])

    post = {"all": [], "category_neutral": []}
    corr_rows = []
    for year in range(2015, 2025):
        rank_end = pd.Period(f"{year}-12", "M")
        win = pd.period_range(max(rank_end - WINDOW + 1, f.index[0]), rank_end, freq="M")  # 35 months in 2015 (data start Feb-2013)
        hold = pd.period_range(rank_end + 1, rank_end + 12, freq="M")
        pos = f.index.get_indexer(win)
        a = {}
        for c in active:
            y = ex.loc[win, c]
            if y.notna().sum() < len(win):                     # need the full ranking window
                continue
            a[c] = alpha(y.to_numpy(), Xall[pos])[0] * 12
        a = pd.Series(a)
        cat = u.loc[a.index, "category"]
        scores = {"all": a, "category_neutral": a - a.groupby(cat).transform("median")}
        for key, sc in scores.items():
            q = pd.qcut(sc.rank(method="first"), NQ, labels=range(1, NQ + 1))
            r_hold = rets.loc[hold, sc.index]
            port = {f"Q{k}": r_hold.loc[:, q[q == k].index].mean(axis=1) for k in range(1, NQ + 1)}
            post[key].append(pd.DataFrame(port))
        # rank correlation of past 36m alpha with the next 12 months' abnormal return
        # (fund excess return minus factor exposure, betas from the ranking window)
        hpos = f.index.get_indexer(hold)
        nxt = {}
        for c in a.index:
            b, _, _, _ = nw_ols(ex.loc[win, c].to_numpy(), Xall[pos], NW_LAGS)
            nxt[c] = 12 * np.nanmean(ex.loc[hold, c].to_numpy() - Xall[hpos][:, 1:] @ b[1:])
        nxt = pd.Series(nxt)
        rho = spearmanr(a, nxt[a.index]).statistic
        rho_cn = spearmanr(scores["category_neutral"], nxt[a.index] - nxt[a.index].groupby(cat).transform("median")).statistic
        corr_rows.append(dict(rank_date=str(rank_end), n_funds=len(a), spearman_all=rho, spearman_category_neutral=rho_cn))

    rows = []
    for key, frames in post.items():
        p = pd.concat(frames)
        p["Q5-Q1"] = p["Q5"] - p["Q1"]
        fx = f.loc[p.index]
        X = np.column_stack([np.ones(len(fx)), fx[FACTORS].to_numpy()])
        for col in p.columns:
            y = p[col].to_numpy() - (0 if col == "Q5-Q1" else fx.RF.to_numpy())
            b, se, _, r2 = nw_ols(y, X, NW_LAGS)
            rows.append(dict(ranking=key, portfolio=col, months=len(p),
                             period=f"{p.index[0]}..{p.index[-1]}",
                             ann_return=(1 + p[col]).prod() ** (12 / len(p)) - 1 if col != "Q5-Q1" else 12 * p[col].mean(),
                             alpha_ann=12 * b[0], alpha_t=b[0] / se[0], r2=r2))
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "alpha_persistence.csv", index=False, float_format="%.4f")
    rc = pd.DataFrame(corr_rows)
    rc.to_csv(RESULTS / "alpha_persistence_rank_corr.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    print(out.round(4).to_string())
    print(rc.round(3).to_string())
    print("mean Spearman:", rc[["spearman_all", "spearman_category_neutral"]].mean().round(3).to_dict(),
          "| years positive:", int((rc.spearman_all > 0).sum()), "/", len(rc))


if __name__ == "__main__":
    main()
