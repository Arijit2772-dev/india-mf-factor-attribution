"""Select funds by rule and download their daily NAV history from mfapi.in.

Selection rule (applied in this order):
 1. From the full mfapi.in scheme list, keep names containing "direct" and "growth"
    and not containing IDCW/dividend/bonus.
 2. Keep names matching category keywords (large cap, bluechip, top 100, flexi,
    mid cap, small cap, ELSS/tax saver, Nifty 50 index).
 3. Download each candidate (plain GET, sequential, 0.3 s sleep, cached on disk).
 4. Keep a scheme if its AMFI/SEBI category in the mfapi metadata is one of the target
    categories (index funds: "Index Funds" category AND name contains "Nifty 50"
    but not "Next 50"/"Equal"/"Value"/"Quality" etc.), its first NAV is on or before
    2013-03-31 and its last NAV is on or after 2025-12-01.
 5. Drop duplicate scheme names (keep lowest scheme code).
Output: data/raw/navs/<code>.json (cache), data/fund_universe.csv, data/navs_daily.parquet-free csv.
"""
import json
import re
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CACHE = RAW / "navs"
LIST_URL = "https://api.mfapi.in/mf"
SCHEME_URL = "https://api.mfapi.in/mf/{}"

NAME_KEYWORDS = (r"large cap|largecap|bluechip|top 100|flexi|mid cap|midcap|small cap|smallcap|"
                 r"elss|tax saver|taxsaver|tax plan|long term equity|nifty 50")
# AMFI category labels appear in two spellings ("Equity Scheme - X" / "Equity Schemes - X")
CATEGORY_PATTERNS = [
    (r"^Equity Schemes? - Large Cap Fund$", "Large Cap"),
    (r"^Equity Schemes? - Flexi Cap Fund$", "Flexi Cap"),
    (r"^Equity Schemes? - Mid Cap Fund$", "Mid Cap"),
    (r"^Equity Schemes? - Small Cap Fund$", "Small Cap"),
    (r"^Equity Schemes? - ELSS", "ELSS"),
]
INDEX_EXCLUDE = r"next 50|equal|value|quality|alpha|low vol|momentum|shariah|100|arbitrage|etf"
START_CUTOFF = pd.Timestamp("2013-03-31")
END_CUTOFF = pd.Timestamp("2025-12-01")


def get_json(url, session):
    for attempt in range(4):
        try:
            r = session.get(url, timeout=60)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"failed: {url}")


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.headers["User-Agent"] = "research-script"
    list_path = RAW / "scheme_list.json"
    if not list_path.exists():
        list_path.write_text(json.dumps(get_json(LIST_URL, s)))
    schemes = json.loads(list_path.read_text())

    cands = [x for x in schemes
             if re.search("direct", x["schemeName"], re.I)
             and re.search("growth", x["schemeName"], re.I)
             and not re.search("idcw|dividend|bonus", x["schemeName"], re.I)
             and re.search(NAME_KEYWORDS, x["schemeName"], re.I)]
    print(f"{len(schemes)} schemes in list, {len(cands)} name-matched candidates")

    rows = []
    for i, x in enumerate(cands):
        code = x["schemeCode"]
        f = CACHE / f"{code}.json"
        if not f.exists():
            f.write_text(json.dumps(get_json(SCHEME_URL.format(code), s)))
            time.sleep(0.3)
        d = json.loads(f.read_text())
        meta, data = d.get("meta", {}), d.get("data", [])
        if not data:
            continue
        dates = pd.to_datetime([p["date"] for p in data], format="%d-%m-%Y")
        cat_raw = meta.get("scheme_category") or ""
        name = meta.get("scheme_name") or x["schemeName"]
        cat = next((c for pat, c in CATEGORY_PATTERNS if re.search(pat, cat_raw)), None)
        if cat is None and "Index Funds" in cat_raw and re.search(r"nifty 50", name, re.I) \
                and not re.search(INDEX_EXCLUDE, name, re.I):
            cat = "Index (Nifty 50)"
        rows.append(dict(code=code, name=name, fund_house=meta.get("fund_house"),
                         category_raw=cat_raw, category=cat,
                         first_nav=dates.min(), last_nav=dates.max(), n_obs=len(data)))
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(cands)}")

    allc = pd.DataFrame(rows)
    allc.to_csv(ROOT / "data" / "candidates_all.csv", index=False)
    u = allc[allc.category.notna()
             & (allc.first_nav <= START_CUTOFF)
             & (allc.last_nav >= END_CUTOFF)].copy()
    u["name_key"] = u.name.str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
    u = u.sort_values("code").drop_duplicates("name_key").drop(columns="name_key")
    u = u.sort_values(["category", "name"])
    print(f"in target categories (any history): {allc.category.notna().sum()}")
    print(f"selected: {len(u)}")
    print(u.category.value_counts().to_string())
    u.to_csv(ROOT / "data" / "fund_universe.csv", index=False)

    navs = []
    for code in u.code:
        d = json.loads((CACHE / f"{code}.json").read_text())
        df = pd.DataFrame(d["data"])
        df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y")
        df["nav"] = pd.to_numeric(df["nav"], errors="coerce")
        df["code"] = code
        navs.append(df)
    pd.concat(navs).sort_values(["code", "date"]).to_csv(ROOT / "data" / "navs_daily.csv", index=False)


if __name__ == "__main__":
    main()
