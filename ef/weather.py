"""Actual and forecast weather at the region weather points.

Actual weather: ERA5/ERA5T 2 m temperature and dew point (Copernicus Climate Change Service), read from Google's public
ARCO-ERA5 store, about 6 days behind real time. Hours after ERA5T ends are filled from NOAA GEFS control-member
analyses (00, 06, 12 and 18Z cycles, steps 0 and 3), marked src="gefs_an", and replaced by ERA5T once it arrives.
Forecast weather: NOAA GEFS v12, all 31 members, from the public bucket noaa-gefs-pds: steps 0-384 h of the issue day's
00Z run and steps 408-804 h of the previous day's 00Z run (its long tail posts 25-28 h after the run starts).
Region values are population-weighted means of the points (Census Vintage 2024 metro population)."""
import os, glob, time, numpy as np, pandas as pd, requests, numcodecs
from concurrent.futures import ThreadPoolExecutor
from . import core as E, gefs_lib as G

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WDIR = f"{ROOT}/data/weather"
PTS = pd.read_csv(f"{ROOT}/data/static/points.csv")
ARCO = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
T0 = pd.Timestamp("1900-01-01")   # ARCO time index = hours since 1900-01-01
MEMBERS = ["gec00"] + ["gep%02d" % i for i in range(1, 31)]
D_STEPS = list(range(0, 241, 3)) + list(range(246, 385, 6))
P_STEPS = list(range(408, 805, 6))

def _weights():
    out = {}
    for reg in E.REGIONS:
        p = PTS[PTS.region == reg]; out[reg] = (p.index.values, (p.weight / p.weight.sum()).values)
    return out
WTS = _weights()

def to_regions(T, Td, index, src):
    """Point arrays (hours x points, deg C) -> long frame of region T, Td."""
    rows = []
    for reg, (ix, w) in WTS.items():
        rows.append(pd.DataFrame({"utc": index, "T": (T[:, ix] @ w).astype("float32"), "Td": (Td[:, ix] @ w).astype("float32"),
                                  "region": reg, "src": src}))
    return pd.concat(rows, ignore_index=True)

def load(since=None):
    fs = sorted(glob.glob(f"{WDIR}/*.parquet"))
    if since is not None: fs = [f for f in fs if os.path.basename(f)[:7] >= f"{since:%Y-%m}"]
    wx = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    return {reg: g.set_index("utc").sort_index()[["T", "Td"]] for reg, g in wx.groupby("region")}

def last_hour(src=None):
    f = sorted(glob.glob(f"{WDIR}/*.parquet"))[-1]; w = pd.read_parquet(f)
    if src: w = w[w.src == src]
    if w.empty:
        f = sorted(glob.glob(f"{WDIR}/*.parquet"))[-2]; w = pd.read_parquet(f); w = w[w.src == src] if src else w
    return w.utc.max()

def save(new):
    """Upsert region rows by (region, utc); ERA5 rows replace analysis rows."""
    for (y, mo), g in new.groupby([new.utc.dt.year, new.utc.dt.month]):
        f = f"{WDIR}/{y}-{mo:02d}.parquet"
        old = pd.read_parquet(f) if os.path.exists(f) else g.iloc[:0]
        x = pd.concat([old, g]); x["rank"] = (x.src == "era5").astype(int)
        x = x.sort_values(["region", "utc", "rank"], kind="stable").drop_duplicates(["region", "utc"], keep="last").drop(columns="rank")
        x.to_parquet(f, index=False, compression="zstd")

# ------------------------------------------------------------------ ERA5T from ARCO
def update_era5(workers=16):
    S = requests.Session(); S.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=workers))
    meta = S.get(ARCO + "/.zmetadata", timeout=60).json()["metadata"]
    stop = pd.Timestamp(meta[".zattrs"]["valid_time_stop_era5t"]) + pd.Timedelta(hours=23)
    codec = numcodecs.get_codec(meta["2m_temperature/.zarray"]["compressor"])
    rows = np.rint((90 - PTS.lat) / 0.25).astype(int).values; cols = np.rint((PTS.lon % 360) / 0.25).astype(int).values
    start = last_hour("era5") + pd.Timedelta(hours=1)
    if start > stop: return 0
    hrs = pd.date_range(start, stop, freq="h")
    def get(var, t):
        i = int((t - T0) / pd.Timedelta(hours=1))
        for a in range(5):
            try:
                r = S.get(f"{ARCO}/{var}/{i}.0.0", timeout=120)
                if r.status_code == 404: return np.full(len(rows), np.nan, np.float32)
                r.raise_for_status()
                return np.frombuffer(codec.decode(r.content), "<f4").reshape(721, 1440)[rows, cols] - 273.15
            except Exception:
                time.sleep(3 * (a + 1))
        return np.full(len(rows), np.nan, np.float32)
    with ThreadPoolExecutor(workers) as ex:
        T = np.vstack(list(ex.map(lambda t: get("2m_temperature", t), hrs)))
        Td = np.vstack(list(ex.map(lambda t: get("2m_dewpoint_temperature", t), hrs)))
    ok = np.isfinite(T).all(1) & np.isfinite(Td).all(1)
    if ok.any(): save(to_regions(T[ok], Td[ok], hrs[ok], "era5"))
    return int(ok.sum())

# ------------------------------------------------------------------ GEFS
_rows = np.rint((90 - PTS.lat) / 0.5).astype(int).values; _cols = np.rint((PTS.lon % 360) / 0.5).astype(int).values

def _fetch(task):
    date, cyc, m, fh = task
    u = G.url(date, m, fh, cyc)
    for a in range(5):
        try:
            ix = G.index(u); out = {}
            for var in ("TMP", "RH"):
                if var == "RH" and fh > 240: continue
                v, _, _ = G.field(u, ix, var, "2 m above ground"); out[var] = v[_rows, _cols].astype("float32")
            return task, out
        except Exception as e:
            if "404" in str(e): return task, None
            time.sleep(3 * (a + 1))
    return task, None

def analysis_bias(era_end, workers=32, days=30):
    cyc = pd.date_range((era_end - pd.Timedelta(days=days)).floor("6h"), era_end - pd.Timedelta(hours=6), freq="6h")
    with ThreadPoolExecutor(workers) as ex: res = list(ex.map(_fetch, [(c.strftime("%Y%m%d"), c.strftime("%H"), "gec00", 0) for c in cyc]))
    era = _era5_points(cyc)
    dT = {h: [] for h in (0, 6, 12, 18)}; dTd = {h: [] for h in (0, 6, 12, 18)}
    for (d, c, m, fh), o in res:
        t = pd.Timestamp(d) + pd.Timedelta(hours=int(c))
        if o is None or "RH" not in o or t not in era: continue
        T = o["TMP"] - 273.15; dT[int(c)].append(T - era[t][0]); dTd[int(c)].append(E.dewpoint_from_rh(T, o["RH"]) - era[t][1])
    z = np.zeros(len(PTS))
    return ({h: np.mean(v, 0) if len(v) >= 10 else z for h, v in dT.items()}, {h: np.mean(v, 0) if len(v) >= 10 else z for h, v in dTd.items()})

def _era5_points(times, workers=16):
    """Point-level ERA5 T, Td for a few hours (ARCO)."""
    S = requests.Session(); S.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=workers))
    meta = S.get(ARCO + "/.zmetadata", timeout=60).json()["metadata"]; codec = numcodecs.get_codec(meta["2m_temperature/.zarray"]["compressor"])
    rows = np.rint((90 - PTS.lat) / 0.25).astype(int).values; cols = np.rint((PTS.lon % 360) / 0.25).astype(int).values
    def get(a):
        var, t = a; i = int((t - T0) / pd.Timedelta(hours=1))
        for k in range(5):
            try:
                r = S.get(f"{ARCO}/{var}/{i}.0.0", timeout=120); r.raise_for_status()
                return np.frombuffer(codec.decode(r.content), "<f4").reshape(721, 1440)[rows, cols] - 273.15
            except Exception: time.sleep(2 * (k + 1))
        return None
    with ThreadPoolExecutor(workers) as ex:
        T = list(ex.map(get, [("2m_temperature", t) for t in times])); Td = list(ex.map(get, [("2m_dewpoint_temperature", t) for t in times]))
    return {t: (a, b) for t, a, b in zip(times, T, Td) if a is not None and b is not None}

def update_analysis(D, workers=32):
    """Control-member analyses (steps 0 and 3 of each 6-hourly cycle) from the end of ERA5T to D 15Z."""
    start = last_hour("era5") + pd.Timedelta(hours=1)
    # cycles through D 06Z (posted by about 12Z); the last one's steps 6 and 9 carry the hours to D 15Z, which the
    # 16:23 UTC issue needs for the recent-error correction (the backtest had observed weather to D 12Z)
    cycles = pd.date_range(start.floor("6h"), D + pd.Timedelta(hours=6), freq="6h")
    tasks = [(c.strftime("%Y%m%d"), c.strftime("%H"), "gec00", fh) for c in cycles for fh in ((0, 3, 6, 9) if c == cycles[-1] else (0, 3))]
    with ThreadPoolExecutor(workers) as ex: res = list(ex.map(_fetch, tasks))
    rec = {}
    for (d, cyc, m, fh), out in res:
        if out is None or "RH" not in out: continue
        t = pd.Timestamp(d) + pd.Timedelta(hours=int(cyc) + fh)
        rec[t] = (out["TMP"] - 273.15, E.dewpoint_from_rh(out["TMP"] - 273.15, out["RH"]))
    if not rec: return 0
    idx = pd.DatetimeIndex(sorted(rec)); T = np.vstack([rec[t][0] for t in idx]); Td = np.vstack([rec[t][1] for t in idx])
    # Analyses differ from ERA5 by up to ~2 deg C in some regions. Remove the mean point-level difference by cycle hour,
    # measured on the 30 days of step-0 analyses before ERA5T ends (rebuilt every run).
    bT, bTd = analysis_bias(start, workers)
    hod = np.asarray(idx.hour) // 6 * 6
    T = T - np.vstack([bT[h] for h in hod]); Td = Td - np.vstack([bTd[h] for h in hod])
    hrs = pd.date_range(max(start, idx[0]), idx[-1], freq="h")
    Ti = pd.DataFrame(T, index=idx).reindex(idx.union(hrs)).interpolate("time").reindex(hrs).values
    Tdi = pd.DataFrame(Td, index=idx).reindex(idx.union(hrs)).interpolate("time").reindex(hrs).values
    save(to_regions(Ti, Tdi, hrs, "gefs_an"))
    return len(hrs)

def gefs_members(D, workers=48):
    """All 31 members: D 00Z run steps 0-384 h, D-1 00Z run steps 408-804 h. Returns long frame and a fetch log."""
    d = D.strftime("%Y%m%d"); p = (D - pd.Timedelta(days=1)).strftime("%Y%m%d")
    tasks = [(d, "00", m, fh) for m in MEMBERS for fh in D_STEPS] + [(p, "00", m, fh) for m in MEMBERS for fh in P_STEPS]
    with ThreadPoolExecutor(workers) as ex: res = list(ex.map(_fetch, tasks))
    recs = []; missing = 0
    for (date, cyc, m, fh), out in res:
        if out is None: missing += 1; continue
        valid = pd.Timestamp(date) + pd.Timedelta(hours=fh)
        for var, v in out.items(): recs.append((m, fh, valid, var, v))
    return recs, {"requested": len(tasks), "missing": missing}

def member_paths(recs, D, region, bias, bias_hour, bias_td):
    """Hourly T, Td per member for D 00Z .. D+800 h, bias-corrected exactly as in the backtest (the D run's steps 0-21
    stand in for the observed hours the backtest took from ERA5)."""
    ix, w = WTS[region]
    hrs = pd.date_range(D, D + pd.Timedelta(hours=800), freq="h")
    by = {}
    for m, fh, valid, var, v in recs: by.setdefault(m, {}).setdefault(var, {})[valid] = v
    lead_day = ((hrs - D) / pd.Timedelta(days=1)).astype(int)
    b = bias[bias.region == region].set_index(["month", "lead_day"])["bias"]
    bh = bias_hour[bias_hour.region == region].set_index(["month", "wk", "hour"])["bias_hour"]
    bt = bias_td[bias_td.region == region].set_index(["month", "lead_day"])["bias_td"]
    corr_T = b.reindex(list(zip(hrs.month, np.minimum(lead_day, 33)))).fillna(0).values
    wk = np.minimum((np.maximum(lead_day, 1) - 1) // 7, 4)
    corr_T = corr_T + np.where(lead_day >= 1, bh.reindex(list(zip(hrs.month, wk, hrs.hour))).fillna(0).values, 0)
    corr_Td = np.where(lead_day >= 1, bt.reindex(list(zip(hrs.month, lead_day))).fillna(0).values, 0)
    out = {}
    for m, vv in by.items():
        if "TMP" not in vv: continue
        tt = sorted(vv["TMP"]); T = pd.Series([float(vv["TMP"][t][ix] @ w) - 273.15 for t in tt], index=pd.DatetimeIndex(tt))
        rr = sorted(vv.get("RH", {}))
        Td = pd.Series([float(E.dewpoint_from_rh(vv["TMP"][t][ix] - 273.15, vv["RH"][t][ix]) @ w) for t in rr], index=pd.DatetimeIndex(rr), dtype=float)
        T = T[~T.index.duplicated()].reindex(hrs).interpolate(limit_area="inside")
        Td = Td[~Td.index.duplicated()].reindex(hrs).interpolate(limit_area="inside")
        out[m] = pd.DataFrame({"T": T.values - corr_T, "Td": Td.values - corr_Td}, index=hrs)
    return out
