"""Regional hourly demand from EIA-930 balancing-authority data, rebuilt from EIA's six-month BALANCE files.
Source: U.S. Energy Information Administration, Form EIA-930 (Hourly Electric Grid Monitor),
https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/ . The current file is refreshed by EIA several times a day.

Screening rule v1 (same as the backtest):
 an hour of a BA's raw demand is flagged if it is missing, <= 0, outside [median/3, median*3] of that BA's rolling
 31-day same-hour median, or EIA itself filled it (imputed column). A region-hour is usable only if flagged BAs make up
 under 2% of the region's typical demand and no BA is missing. Flagged hours use EIA's adjusted value in the total.
Each run rebuilds the last 45 days from the downloaded file(s) and rewrites only those monthly files; older months
are left as they were (EIA revisions to old hours are not picked up, and grading freezes the actual it used)."""
import os, io, glob, hashlib, time, numpy as np, pandas as pd, requests
from . import core as E

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DDIR = f"{ROOT}/data/demand"
BASE = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles"
KEEP = {"Balancing Authority": "ba", "UTC Time at End of Hour": "utc_end", "Demand Forecast (MW)": "df",
        "Demand (MW)": "d_raw", "Demand (MW) (Imputed)": "d_imputed", "Demand (MW) (Adjusted)": "d_adj"}
REBUILD_DAYS = 45      # hours rebuilt each run
CONTEXT_DAYS = 31      # extra days read before that, so rolling medians have a full window

def half_name(t):
    return f"EIA930_BALANCE_{t.year}_{'Jan_Jun' if t.month <= 6 else 'Jul_Dec'}.csv"

def fetch(name, log, may_be_missing=False):
    for a in range(5):
        try:
            r = requests.get(f"{BASE}/{name}", timeout=600, headers={"User-Agent": "electricity-forecast (GitHub Actions)"})
            # a file EIA has not posted comes back as a 404 or as an HTML page with status 200
            absent = r.status_code == 404 or (r.ok and "html" in r.headers.get("Content-Type", "").lower())
            if absent and may_be_missing:
                log.append({"file": name, "missing": True}); print(f"::warning::{name} is not posted yet; using the previous half-year file only")
                return None
            if absent: raise RuntimeError(f"{name} is not posted (status {r.status_code}, {r.headers.get('Content-Type')})")
            r.raise_for_status(); break
        except Exception as e:
            if a == 4: raise
            time.sleep(10 * (a + 1))
    log.append({"file": name, "bytes": len(r.content), "sha256": hashlib.sha256(r.content).hexdigest(),
                "last_modified": r.headers.get("Last-Modified")})
    df = pd.read_csv(io.BytesIO(r.content), usecols=list(KEEP), thousands=",", low_memory=False).rename(columns=KEEP)
    df["utc_end"] = pd.to_datetime(df["utc_end"], format="%m/%d/%Y %I:%M:%S %p")
    for c in ("df", "d_raw", "d_imputed", "d_adj"): df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    return df

def build(a, bas, start):
    """Same steps as the backtest's build_regions.py, applied to a window of BA rows. Returns region rows from `start`."""
    regmap = dict(zip(bas.ba, bas.region))
    a = a[a.ba.isin(regmap)].copy(); a["region"] = a.ba.map(regmap)
    a["utc"] = a.utc_end - pd.Timedelta(hours=1)
    a = a.drop_duplicates(["ba", "utc"]).sort_values(["ba", "utc"]); a["hod"] = a.utc.dt.hour
    # each BA counts only inside its reporting span. A BA still reporting (seen in the last 30 days) counts to the end of
    # the window, so a late or missing hour makes the region-hour unusable instead of silently dropping that BA.
    end = a.utc.max()
    sp = a[a.d_raw > 0].groupby("ba").utc.agg(["min", "max"])
    first = pd.to_datetime(bas.set_index("ba").first_utc_end) - pd.Timedelta(hours=1)
    sp["min"] = np.minimum(sp["min"], first.reindex(sp.index).fillna(sp["min"]))
    sp["max"] = np.where(sp["max"] >= end - pd.Timedelta(days=30), end, sp["max"])
    # complete hourly grid per BA inside its span (missing rows become missing hours)
    grid = [pd.DataFrame({"ba": b, "utc": pd.date_range(max(r["min"], a.utc.min()), r["max"], freq="h")}) for b, r in sp.iterrows()]
    a = pd.concat(grid).merge(a.drop(columns=["utc_end"]), on=["ba", "utc"], how="left")
    a["region"] = a.ba.map(regmap); a["hod"] = a.utc.dt.hour
    x = a.d_raw.where(a.d_raw > 0)
    med = x.groupby([a.ba, a.hod]).transform(lambda s: s.rolling(31, min_periods=10, center=True).median())
    bad = x.isna() | (x > 3 * med) | (x < med / 3) | a.d_imputed.notna()
    a["flag"] = bad; a["d_use"] = np.where(bad, a.d_adj, a.d_raw)
    a["typ"] = med.fillna(a.groupby("ba").d_raw.transform("median"))
    a["df_ok"] = a["df"].where((a["df"] > 0) & (a["df"] < 3 * a.typ) & (a["df"] > a.typ / 3))
    a = a[a.utc >= start]
    g = a.groupby(["region", "utc"])
    r = pd.DataFrame({"demand": g.d_use.sum(min_count=1).astype("float32"), "n_ba": g.ba.count(),
                      "flag_share": g.apply(lambda d: (d.typ * d.flag).sum() / max(d.typ.sum(), 1e-9), include_groups=False),
                      "missing_any": g.d_use.apply(lambda s: s.isna().any()),
                      "op_fcst": g.df_ok.sum(min_count=1).astype("float32"),
                      "op_fcst_share": g.apply(lambda d: (d.typ * d.df_ok.notna()).sum() / max(d.typ.sum(), 1e-9), include_groups=False)}).reset_index()
    r["usable"] = (r.flag_share < 0.02) & (~r.missing_any)
    r["op_usable"] = r.op_fcst_share > 0.98
    return r

def update(now=None):
    now = pd.Timestamp(now or pd.Timestamp.now("UTC").tz_localize(None))
    start = (now - pd.Timedelta(days=REBUILD_DAYS)).floor("D"); ctx = start - pd.Timedelta(days=CONTEXT_DAYS)
    names = sorted({half_name(ctx), half_name(now)})
    # early in January and July EIA may not have posted the new half-year file yet: the previous one then covers the window
    log = []; a = pd.concat([fetch(n, log, may_be_missing=(n == half_name(now) and len(names) > 1)) for n in names], ignore_index=True)
    a = a[a.utc_end > ctx]
    bas = pd.read_csv(f"{ROOT}/data/static/ba_regions.csv")
    # last posted hour per BA, logged with each forecast to pin down when the needed hours reach the file
    lb = a[(a.d_raw > 0) & a.ba.isin(bas.ba)].groupby("ba").utc_end.max()
    log[-1 if "sha256" in log[-1] else 0]["ba_last_hour_end_utc"] = {b: t.strftime("%Y-%m-%d %H:%M") for b, t in lb.items()}
    r = build(a, bas, start)
    # rewrite the monthly files the window touches, keeping rows before `start`
    for (y, mo), g in r.groupby([r.utc.dt.year, r.utc.dt.month]):
        f = f"{DDIR}/{y}-{mo:02d}.parquet"
        old = pd.read_parquet(f) if os.path.exists(f) else g.iloc[:0]
        new = pd.concat([old[old.utc < start], g]).sort_values(["region", "utc"])
        new.to_parquet(f, index=False, compression="zstd")
    return r, log

def load(since=None):
    fs = sorted(glob.glob(f"{DDIR}/*.parquet"))
    if since is not None: fs = [f for f in fs if os.path.basename(f)[:7] >= f"{since:%Y-%m}"]
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
