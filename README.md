# What really drives Indian equity mutual fund returns?

[![tests](https://github.com/Arijit2772-dev/india-mf-factor-attribution/actions/workflows/tests.yml/badge.svg)](https://github.com/Arijit2772-dev/india-mf-factor-attribution/actions/workflows/tests.yml)

**Interactive website: https://arijit2772-dev.github.io/india-mf-factor-attribution/**

Factor attribution of 81 Indian active equity mutual funds (direct plans, growth option) against the IIM Ahmedabad Fama-French-Momentum factors, February 2013 to December 2025 (155 months). Eight Nifty 50 index funds serve as controls.

Every number below comes from the scripts in `src/` and the CSVs in `results/`.

## Question

After accounting for market, size, value and momentum exposure, do Indian active equity funds earn alpha net of fees? And which factor exposures explain their returns?

## Short answer

- **Most of the return is market beta.** The median R² of a CAPM regression on the IIMA market factor is 0.83 for active funds. Adding SMB, HML and WML lifts it only to 0.86.
- **Size tilts match the fund labels.** Average SMB loading is -0.07 for large-cap funds, 0.26 for mid-cap funds and 0.42 for small-cap funds. All 8 small-cap funds and 14 of 15 mid-cap funds have SMB t > 2.
- **Funds lean away from momentum, not toward it.** The average WML loading is negative in every category (-0.06 to -0.09). 36 of 81 funds have WML t < -2, and none has WML t > 2.
- **Measured alpha is positive and concentrated in mid and small caps.** The median 4-factor alpha is +2.4% a year net of fees. 22 of 81 funds have alpha t > 2: 11 of 15 mid-cap funds, 4 of 8 small-cap funds, and only 7 of the 58 large-cap, flexi-cap and ELSS funds. One fund has t < -2.
- **Luck does not explain all 22, but the evidence is weaker than "22 vs 2" suggests.** Under a normal null you would expect 1.8 funds with t > 2. A zero-alpha bootstrap that keeps cross-fund correlation expects 2.9 on average, but its 95th percentile is 17 because fund residuals move together. 22 or more happened in 4.0% of bootstrap runs (p = 0.040).
- **Part of the "alpha" is the factor model, not skill.** Nifty 50 index funds, which cannot pick stocks, get a 4-factor alpha of +0.7% to +1.2% a year. A passive Nifty Midcap 150 index fund gets +3.6% a year over Oct 2019 to Dec 2025, which equals the median active mid-cap fund (+3.6%) over the same window. Small caps look different: the passive Smallcap 250 index fund gets -1.9%, against a median of +4.2% for active small-cap funds, and 7 of 8 active funds beat it.
- **Past alpha predicts future alpha only weakly.** Ranking funds each December by their previous 3-year alpha, the top fifth beat the bottom fifth by 2.1% a year of 4-factor alpha over the next year (t = 1.98, 2016-2025). Within categories the gap is 1.6% (t = 1.79). Rank correlation between past and next-year alpha averaged 0.20 and was positive in 8 of 10 years.

## Data

**Fund NAVs.** Daily NAVs from the public [mfapi.in](https://www.mfapi.in/) JSON API (which republishes AMFI NAVs), fetched with plain GET requests, sequentially, with a 0.3 s pause. Fund selection is rule-based (`src/fetch_navs.py`):

1. From the full mfapi.in list (38,089 scheme codes), keep names containing "direct" and "growth" and not containing IDCW, dividend or bonus.
2. Keep names matching category keywords (large cap, bluechip, top 100, flexi, mid cap, small cap, ELSS/tax saver, Nifty 50): 406 candidates.
3. Keep schemes whose AMFI category in the mfapi metadata is Large Cap, Flexi Cap, Mid Cap, Small Cap or ELSS. For index funds, keep "Index Funds" schemes whose name contains "Nifty 50" and none of "Next 50", "equal", "value", "quality" and similar. 243 candidates are in a target category.
4. Require a first NAV on or before 31 Mar 2013 and a last NAV on or after 1 Dec 2025, then drop duplicate names.

Result: 89 funds. There are 21 large-cap, 15 flexi-cap, 22 ELSS, 15 mid-cap and 8 small-cap funds (81 active), plus 8 Nifty 50 index funds. The list is in `data/fund_universe.csv`, which is rebuilt by the script. Every fund has all 155 monthly returns.

The category is the fund's current SEBI category. Many funds were renamed or re-mandated in the 2017-18 SEBI recategorisation, so a fund labelled "Flexi Cap" today may have had a different mandate in 2014.

**Factors.** IIMA Indian Fama-French-Momentum data library, monthly, survivorship-bias adjusted, December 2025 release (`src/download_factors.py`). The columns are MF (market excess return), SMB, HML, WML and RF, all in percent. The CSV is downloaded, not committed.

## Method

- Month-end NAV is the last NAV published in each calendar month. The monthly return is NAV_t / NAV_{t-1} - 1, and excess return is that minus the IIMA RF for the month. Non-positive NAVs are dropped.
- For each fund, I estimate OLS regressions with Newey-West (Bartlett, 3 lags) standard errors:
  - CAPM: `r - rf = a + b*MF`
  - 4-factor: `r - rf = a + b*MF + s*SMB + h*HML + w*WML`
  - Robustness ("N50 4-factor"): the same model with the market factor replaced by the equal-weighted average return of the 8 Nifty 50 index funds minus RF.
- Alpha is annualised as 12 x the monthly intercept. NAVs are after expenses, so alpha is net of fees.
- **False discovery bootstrap** (`src/bootstrap.py`), a simplified version of Fama and French (2010):
  1. Subtract each fund's estimated alpha from its returns, so true alpha is zero while betas and residuals are kept.
  2. Resample the 155 months with replacement, using the same draw for all funds so cross-fund correlation is preserved.
  3. Re-estimate every regression and repeat 2,000 times (seed fixed).
- **Passive benchmark check** (`src/passive_benchmark_check.py`): the same 4-factor regression for the Motilal Oswal Nifty Midcap 150 and Smallcap 250 index funds. These are the oldest such direct-plan index funds, so the window is Oct 2019 to Dec 2025 (75 months). Active mid-cap and small-cap funds are re-estimated on the same window for comparison.
- The numpy Newey-West implementation used in the bootstrap is asserted equal to statsmodels' HAC output for every fund.

## Results

### Sanity check: Nifty 50 index funds

**Pipeline check (passed).** Each index fund is regressed on the average of the other seven (`results/index_fund_pipeline_check.csv`). Beta ranges from 0.980 to 1.009 and R² from 0.9958 to 0.9998. Annual tracking differences fall between -0.31% and +0.29%. NAV parsing, month-end alignment and return construction are working.

**Index funds against the IIMA factors (did not meet the expected R² of about 0.99)** (`results/index_fund_sanity.csv`):

| | CAPM alpha (%/yr) | CAPM beta | CAPM R² | 4F alpha (%/yr) | 4F SMB | 4F R² |
|---|---|---|---|---|---|---|
| Range across 8 index funds | -1.55 to -1.07 | 0.90 to 0.92 | 0.84 | +0.65 to +1.16 | -0.17 | 0.88 |

The CAPM alpha is small and negative (t between -0.81 and -0.56), as expected. Beta is 0.91, not 1, and R² is 0.84, not 0.99. This is not a data error:

- The month-to-month correlation between the index funds and MF peaks at lag 0 (0.92), against 0.03 at lag -1 and 0.00 at lag +1, so the dates line up.
- The index funds track each other almost perfectly (pipeline check above).
- The gap comes from the benchmark. The IIMA market factor covers all BSE and NSE stocks after micro-cap and penny-stock filters, while the Nifty 50 holds the 50 largest. The -0.17 SMB loading of every index fund shows this size difference. For example, in January 2024 MF was +4.0% while the HDFC Nifty 50 index fund's excess return was -0.6%.

Consequence: under the 4-factor model, a pure Nifty 50 portfolio shows a +0.7% to +1.2% a year "alpha". Model alphas for large-cap-heavy funds should be read relative to this level, not relative to zero.

### Category summary (4-factor model, 2013-02 to 2025-12)

From `results/category_summary.csv`. Loadings are category means. "t > 2" counts the alpha t-statistic.

| Category | N | Median CAPM alpha (%/yr) | Median 4F alpha (%/yr) | Alpha t > 2 | Alpha t < -2 | MF | SMB | HML | WML | Median 4F R² |
|---|---|---|---|---|---|---|---|---|---|---|
| Large Cap | 21 | 0.33 | 1.50 | 2 | 0 | 0.92 | -0.07 | -0.03 | -0.09 | 0.86 |
| Flexi Cap | 15 | 0.56 | 2.28 | 2 | 1 | 0.94 | 0.04 | 0.00 | -0.09 | 0.86 |
| ELSS | 22 | 1.08 | 2.13 | 3 | 0 | 0.94 | 0.05 | -0.01 | -0.07 | 0.86 |
| Mid Cap | 15 | 3.65 | 4.95 | 11 | 0 | 0.93 | 0.26 | 0.03 | -0.06 | 0.85 |
| Small Cap | 8 | 3.67 | 4.95 | 4 | 0 | 0.91 | 0.42 | 0.11 | -0.06 | 0.85 |
| **All active** | 81 | 1.18 | 2.41 | 22 | 1 | 0.93 | 0.09 | 0.01 | -0.08 | 0.86 |
| Index (Nifty 50) | 8 | -1.30 | 0.85 | 0 | 0 | 0.96 | -0.17 | -0.07 | -0.14 | 0.88 |

The robustness model uses Nifty 50 index funds as the market. Under it, the median active alpha is 1.79% a year, with 25 funds at t > 2 and 2 at t < -2. The median R² rises to 0.91 overall and 0.95 for large-cap funds, so the Nifty 50 explains large-cap funds better than the broad IIMA market does. The mid-cap median alpha is almost unchanged at 4.95%.

![Fund alphas by category](results/figures/alpha_by_category.png)

![Category factor loadings](results/figures/category_loadings.png)

### How many significant alphas would luck produce?

From `results/false_discovery_summary.csv` (81 active funds, 2,000 bootstrap runs).

| Model | Actual t > 2 | Expected, normal | Bootstrap mean | Bootstrap 95th pct | p (count ≥ actual) | Actual t < -2 | Bootstrap mean t < -2 |
|---|---|---|---|---|---|---|---|
| IIMA 4-factor | 22 | 1.8 | 2.9 | 17 | 0.040 | 1 | 2.2 |
| N50 4-factor | 25 | 1.8 | 2.4 | 12 | 0.013 | 2 | 2.3 |

The cross-section of t-statistics sits to the right of the null at every percentile from the 5th upward (`results/bootstrap_percentiles.csv`). The actual median t is 1.33, against a bootstrap median of 0.06.

The bootstrap tests one null: all funds have zero alpha under this model. It cannot tell manager skill apart from a premium that the four factors miss and that many funds share, such as a mid-cap premium. The passive check below addresses that.

![t-stat distribution vs bootstrap null](results/figures/alpha_tstat_vs_null.png)

### Is mid-cap and small-cap "alpha" skill? Passive benchmark check, Oct 2019 to Dec 2025

From `results/passive_benchmark_check.csv`.

| Fund | 4F alpha (%/yr) | t | SMB | R² |
|---|---|---|---|---|
| Nifty Midcap 150 index fund (passive) | +3.60 | 1.43 | 0.18 | 0.91 |
| Median of 15 active mid-cap funds | +3.64 | | 0.21 (mean) | |
| Nifty Smallcap 250 index fund (passive) | -1.87 | -0.64 | 0.54 | 0.93 |
| Median of 8 active small-cap funds | +4.16 | | 0.44 (mean) | |

Over this window, a passive mid-cap index earns the same 4-factor "alpha" as the median active mid-cap fund, and 8 of 15 active mid-cap funds beat it. The IIMA size breakpoint is the 90th percentile of market cap in its universe, according to its breakpoint file. Many Nifty Midcap 150 stocks are therefore likely in the "big" group, and SMB would not capture a mid-cap premium. I did not verify this stock by stock. Small-cap funds did beat their passive index: 7 of 8 have a higher alpha than the Smallcap 250 fund. That result rests on 8 surviving funds and 75 months.

### Does alpha persist? (`src/persistence.py`)

A Carhart (1997) style test, using only information available at each ranking date:

1. Every December from 2015 to 2024, estimate each active fund's 4-factor alpha over the previous 36 months (35 in 2015, because the data start in February 2013).
2. Sort the 81 funds into quintiles by that alpha.
3. Hold each quintile equal-weighted for the next 12 months.
4. Regress the 120 months of post-ranking returns (Jan 2016 to Dec 2025) on the same four factors.

| Quintile by past alpha | Return / yr | Post-ranking 4F alpha (%/yr) | t |
|---|---|---|---|
| Q1 (lowest) | 14.0% | +1.17 | 0.88 |
| Q2 | 14.9% | +2.60 | 1.67 |
| Q3 | 14.8% | +2.26 | 1.45 |
| Q4 | 16.5% | +3.26 | 2.01 |
| Q5 (highest) | 16.7% | +3.27 | 2.04 |
| **Q5 − Q1** | | **+2.09** | **1.98** |

Small-cap funds have high alpha in most windows, so a cross-category ranking could just pick up a premium the factors miss. Ranking on alpha minus the median of the fund's own category gives Q5 − Q1 = +1.62% a year (t = 1.79). The Spearman correlation between past 36-month alpha and next-year abnormal return (betas from the ranking window) averaged 0.20 across the 10 years, 0.12 within categories, and was negative in 2017 and 2021.

The spread is monotone at the ends and borderline significant. There is some persistence, but not enough to pick funds with confidence over a 10-year sample.
Sources: `results/alpha_persistence.csv`, `results/alpha_persistence_rank_corr.csv`.

### Rolling 36-month loadings

![Rolling loadings](results/figures/rolling_loadings.png)

- The control fund (HDFC Nifty 50 Index) has steady negative SMB and WML loadings.
- Nippon India Small Cap keeps an SMB loading of 0.25 to 0.7 throughout.
- Quant Small Cap shows a structural break. Its 36-month market beta is close to 0 in windows ending 2016-2019 and jumps to about 1 after 2020. Its annualised volatility was 5.6% from Feb 2013 to Jun 2019, against a median of 14.8% across all 89 funds over the same period, and 25.4% from Jul 2019 to Dec 2025. Its return correlation with MF went from 0.27 to 0.85.

The data show that this fund did not behave like an equity fund before mid-2019. Quant Mid Cap is similar, with 9.0% volatility before mid-2019. Their full-sample regressions mix two different products. Both have alpha t < 2, and dropping them leaves 22 of 79 funds with t > 2 and a median alpha of 2.41%.

## Limitations

- **Survivorship bias (funds).** Only funds alive in December 2025 under a current-category name are included. Funds merged or closed during 2013-2025 (there were many in the 2017-18 recategorisation) are missing, which biases measured alpha upward. It also affects the persistence test, in a direction that is hard to sign: weak funds that closed would have sat in the bottom quintile. The name filter also misses funds whose current names lack the keywords.
- **Alpha is net of fees.** NAVs are after the expense ratio, so a zero alpha means the manager covered costs. I did not collect expense-ratio data, so I do not convert alphas to gross figures.
- **Factor universe vs fund universe.** IIMA factors are built from a broad BSE+NSE universe, with the size breakpoint at the 90th percentile of market cap. Funds hold mostly large and mid-cap, liquid stocks. As a result, Nifty 50 index funds get R² of 0.84 against MF and a positive 4-factor alpha. Alpha levels depend on this choice, as the Nifty 50 robustness model and the passive mid-cap check show.
- **Short sample.** The sample is 155 months from one market regime in which mid and small caps did very well. The passive check covers only 75 months. The Newey-West standard error of annualised 4-factor alpha is 1.95% a year for the median active fund (range 1.46% to 4.08%).
- **Current categories.** Categories reflect today's SEBI classification, and some funds changed mandate (see Quant Small Cap above).
- **Bootstrap simplifications.** Months are resampled iid, so autocorrelation is not kept. Newey-West t-statistics are recomputed on resampled data to match the estimator used on real data.
- **Data source.** mfapi.in is a free third-party mirror of AMFI data. Data checks (`results/data_checks.csv`) found three Axis funds with a zero NAV on 7 Apr 2013 (dropped) and a one-day +38.8% / -27.9% NAV spike in Quant Small Cap on 27-28 May 2015. Neither falls on a month-end, so neither affects monthly returns. The one other flag is a -15.1% day for JM ELSS on 23 Mar 2020, the COVID crash.

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cd src
../.venv/bin/python download_factors.py        # IIMA factors -> data/raw/
../.venv/bin/python fetch_navs.py              # fund selection + NAVs (about 400 requests, a few minutes)
../.venv/bin/python regressions.py             # per-fund regressions, category summary, sanity checks
../.venv/bin/python bootstrap.py               # false-discovery bootstrap (about 25 s)
../.venv/bin/python passive_benchmark_check.py # mid/small-cap passive comparison
../.venv/bin/python persistence.py             # does past alpha predict future alpha?
../.venv/bin/python figures.py                 # charts
../.venv/bin/python export_site.py             # website data (docs/data.js)
cd .. && .venv/bin/python -m pytest -q          # unit tests: Newey-West vs statsmodels, month-end returns, bootstrap null
```

mfapi.in serves current data, so a later re-run can add NAVs after December 2025. The analysis window is fixed at 2013-02 to 2025-12 in `src/common.py`. Fund selection can change slightly if funds are merged or renamed.

## Files

- `results/fund_regressions.csv`: one row per fund with CAPM, 4-factor and N50 4-factor alphas, t-statistics, loadings and R².
- `results/category_summary.csv`, `results/false_discovery_summary.csv`, `results/bootstrap_percentiles.csv`, `results/passive_benchmark_check.csv`, `results/alpha_persistence.csv`, `results/alpha_persistence_rank_corr.csv`, `results/index_fund_sanity.csv`, `results/index_fund_pipeline_check.csv`, `results/rolling_36m_loadings.csv`, `results/data_checks.csv`, `results/fund_returns_monthly.csv`. `results/bootstrap_tstats.npz` (the simulated t-statistics) is regenerated by `bootstrap.py` and not committed.

## References

- Agarwalla, Jacob and Varma, "Four factor model in Indian equities market", IIMA Working Paper; data library at faculty.iima.ac.in/iffm/Indian-Fama-French-Momentum/.
- Carhart (1997), "On Persistence in Mutual Fund Performance", Journal of Finance.
- Fama and French (2010), "Luck versus Skill in the Cross-Section of Mutual Fund Returns", Journal of Finance.
- Kosowski, Timmermann, Wermers and White (2006), "Can Mutual Fund Stars Really Pick Stocks?", Journal of Finance.
