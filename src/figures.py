"""Charts for the README. Run after regressions.py and bootstrap.py."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from common import FACTORS, FIG, RESULTS, load_factors, monthly_returns

S1, S2, S3, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False,
})


def tstat_distribution():
    z = np.load(RESULTS / "bootstrap_tstats.npz")
    actual, sims = z["ff4_actual"], z["ff4_sims"]
    bins = np.arange(-4, 5.01, 0.5)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.hist(actual, bins=bins, color=S1, edgecolor="white", linewidth=2,
            label=f"Actual funds (N={len(actual)})")
    null_counts = np.histogram(sims.ravel(), bins=bins)[0] / sims.shape[0]
    ax.step(bins[:-1], null_counts, where="post", color=INK, linewidth=2,
            label="Bootstrap null, zero true alpha (avg. count per run)")
    ax.axvline(2, color=GREY, linestyle="--", linewidth=1)
    ax.axvline(-2, color=GREY, linestyle="--", linewidth=1)
    ax.text(2.05, ax.get_ylim()[1] * 0.92, f"t > 2: {int((actual > 2).sum())} actual\n"
            f"vs {(sims > 2).sum(1).mean():.1f} expected", color=INK2, fontsize=9, va="top")
    ax.set_xlabel("t-statistic of 4-factor alpha (Newey-West, 3 lags)")
    ax.set_ylabel("Number of funds")
    ax.set_title("Active fund alpha t-stats vs. a zero-alpha bootstrap", loc="left")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "alpha_tstat_vs_null.png", dpi=160)
    plt.close(fig)


def category_loadings():
    s = pd.read_csv(RESULTS / "category_summary.csv", index_col=0)
    s = s.drop(index="All active")
    cats = list(s.index)
    x = np.arange(len(cats))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (col, lab, c) in enumerate([("mean_SMB", "SMB (size)", S1), ("mean_HML", "HML (value)", S2),
                                       ("mean_WML", "WML (momentum)", S3)]):
        ax.bar(x + (i - 1) * w, s[col], width=w - 0.03, color=c, label=lab)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xticks(x, [c.replace(" (Nifty 50)", "\n(Nifty 50)") for c in cats])
    ax.set_ylabel("Average loading (4-factor model)")
    ax.set_title("Factor loadings by fund category, 2013-2025", loc="left")
    ax.legend(loc="upper left", ncol=3)
    fig.tight_layout()
    fig.savefig(FIG / "category_loadings.png", dpi=160)
    plt.close(fig)


def category_alpha():
    d = pd.read_csv(RESULTS / "fund_regressions.csv")
    order = ["Index (Nifty 50)", "Large Cap", "Flexi Cap", "ELSS", "Mid Cap", "Small Cap"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, c in enumerate(order):
        v = 100 * d.loc[d.category == c, "ff4_alpha_ann"].to_numpy()
        sig = d.loc[d.category == c, "ff4_alpha_t"].abs().to_numpy() > 2
        jitter = np.random.default_rng(i).uniform(-0.15, 0.15, len(v))
        ax.scatter(i + jitter[~sig], v[~sig], s=36, facecolor="white", edgecolor=S1, linewidth=1.5, zorder=3)
        ax.scatter(i + jitter[sig], v[sig], s=36, color=S1, edgecolor="white", linewidth=1, zorder=3)
        ax.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color=INK, linewidth=2)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xticks(range(len(order)), [c.replace(" (Nifty 50)", "\n(Nifty 50)") for c in order])
    ax.set_ylabel("4-factor alpha, % per year (net of fees)")
    ax.set_title("Fund alphas by category (filled = |t| > 2, bar = median)", loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "alpha_by_category.png", dpi=160)
    plt.close(fig)


def rolling_betas():
    funds = {119063: "HDFC Nifty 50 Index (control)", 118778: "Nippon India Small Cap",
             120828: "Quant Small Cap"}
    f = load_factors()
    r = monthly_returns()
    win = 36
    out = {}
    for code in funds:
        y = r[code] - f.RF
        rows = {}
        for end in range(win, len(f) + 1):
            sl = slice(end - win, end)
            yy = y.iloc[sl]
            if yy.isna().any():
                continue
            res = sm.OLS(yy.to_numpy(), sm.add_constant(f[FACTORS].iloc[sl].to_numpy())).fit()
            rows[f.index[end - 1]] = dict(zip(["alpha"] + FACTORS, res.params))
        out[code] = pd.DataFrame(rows).T
    pd.concat(out, names=["code", "month"]).to_csv(RESULTS / "rolling_36m_loadings.csv", float_format="%.4f")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True)
    for ax, fac, title in zip(axes, ["MF", "SMB", "WML"],
                              ["Market beta (MF)", "Size loading (SMB)", "Momentum loading (WML)"]):
        for (code, lab), c in zip(funds.items(), [GREY, S1, S2]):
            s = out[code][fac]
            ax.plot(s.index.to_timestamp(), s.values, color=c, linewidth=2, label=lab)
        ax.axhline(0 if fac != "MF" else 1, color=INK2, linewidth=0.8, linestyle=":")
        ax.set_title(title, loc="left")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Rolling 36-month 4-factor loadings (window end date)", x=0.01, ha="left",
                 fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "rolling_loadings.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    tstat_distribution()
    category_loadings()
    category_alpha()
    rolling_betas()
    print("figures written to", FIG)
