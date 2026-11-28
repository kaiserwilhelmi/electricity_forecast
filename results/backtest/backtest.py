"""Rolling-origin backtest of the 31-day forecast. Weekly origins (Wednesdays), issue time 16:23 UTC.
Stage A (this file): monthly model refits, out-of-sample actual-weather residual pool, weather paths for every origin,
daily total/peak samples per path, benchmark point forecasts. Blend weights, error-correction decay and scoring
are applied afterwards (score.py), so tuning never refits a model.

Rules fixed before any scoring (plan rev 14):
- Demand models train on usable hours in the 3 years before each monthly refit, ending 2 days before it.
- Weather paths: GEFS members (bias-corrected by region, month, lead day using tuning origins only) and past years' ERA5
  weather for the same dates (up to 10 prior years).
- Residual blocks: whole local days of the combined model's out-of-sample relative errors on actual weather,
  from the 3 years before the origin, day of year within 45 days. 8 draws per path per target day.
- Day 1 = the local standard-time day after the origin date; days 1..31."""
import sys, os, glob, pickle, time, numpy as np, pandas as pd
import elec as E

W = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(os.path.dirname(__file__)) + "/")  # scratchpad root
OUT = f"{W}/bt"; os.makedirs(OUT, exist_ok=True)
pts = pd.read_csv(f"{W}/build/region_points.csv")
dem = pd.read_parquet(f"{W}/dl/region_hourly.parquet")
WX = E.load_era5([f"{W}/dl/era5", f"{W}/dl/era5_recent"], pts)
REG = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] != "all" else E.REGIONS
ISSUE_H = 16  # 16:23 UTC; actual demand known for hours beginning < 14 UTC on the origin day
R_DRAWS = 8; N_CLIM = 10; rng = np.random.default_rng(20261128)
bias = pd.read_parquet(f"{W}/bt/gefs_bias.parquet") if os.path.exists(f"{W}/bt/gefs_bias.parquet") else None
bias_td = pd.read_parquet(f"{W}/bt/gefs_bias_td.parquet") if os.path.exists(f"{W}/bt/gefs_bias_td.parquet") else None
bias_hour = pd.read_parquet(f"{W}/bt/gefs_bias_hour.parquet") if os.path.exists(f"{W}/bt/gefs_bias_hour.parquet") else None

def gefs_paths(D, region):
    """Hourly T, Td per GEFS member for valid hours D 00Z .. D+800h, bias-corrected. Returns dict member -> DataFrame."""
    f = f"{W}/dl/gefs/gefs_{D:%Y%m%d}.parquet"
    if not os.path.exists(f): return None
    g = pd.read_parquet(f)
    p = pts[pts.region == region]; w = (p.weight / p.weight.sum()).values; cols = p.index.astype(str)
    T = g[g["var"] == "TMP"]; RH = g[g["var"] == "RH"].set_index(["member", "valid"])
    hrs = pd.date_range(D, D + pd.Timedelta(hours=800), freq="h")
    era = WX[region]
    out = {}
    for m, tm in T.groupby("member"):
        tm = tm.drop_duplicates("valid").set_index("valid").sort_index()
        tK = tm[cols].values - 273.15                        # per point, deg C
        tr = pd.Series(tK @ w, index=tm.index)
        if (m, tm.index[0]) in RH.index:
            rh = RH.loc[m].reindex(tm.index)[cols].values
            td_pt = E.dewpoint_from_rh(tK, rh)
            td = pd.Series(np.where(np.isnan(rh).any(1), np.nan, np.nansum(td_pt * w, 1)), index=tm.index)
        else:
            td = pd.Series(np.nan, index=tm.index)
        # hours D 00Z..12Z: observed weather (stands in for the 00/06/12Z analyses known at the 16:23 UTC issue);
        # 13Z..23Z interpolated to the first forecast step (fh 24). Live runs use the D run's fh 0-21 instead.
        known = pd.date_range(D, D + pd.Timedelta(hours=12), freq="h").intersection(era.index)
        for h in known:
            tr.loc[h] = era.loc[h, "T"]; td.loc[h] = era.loc[h, "Td"]
        tr = tr.sort_index().reindex(hrs).interpolate(limit_area="inside")
        td = td.sort_index().reindex(hrs).interpolate(limit_area="inside")
        lead_day = ((hrs - D) / pd.Timedelta(days=1)).astype(int)
        if bias is not None:
            b = bias[bias.region == region].set_index(["month", "lead_day"])["bias"]
            key = list(zip(hrs.month, np.minimum(lead_day, 33)))
            tr = tr - b.reindex(key).fillna(0).values
        if bias_hour is not None:
            bh = bias_hour[bias_hour.region == region].set_index(["month", "wk", "hour"])["bias_hour"]
            wk = np.minimum((np.maximum(lead_day, 1) - 1) // 7, 4)
            corr = bh.reindex(list(zip(hrs.month, wk, hrs.hour))).fillna(0).values
            tr = tr - np.where(lead_day >= 1, corr, 0)
        if bias_td is not None:
            bt = bias_td[bias_td.region == region].set_index(["month", "lead_day"])["bias_td"]
            ctd = bt.reindex(list(zip(hrs.month, lead_day))).fillna(0).values
            td = td - np.where(lead_day >= 1, ctd, 0)
        out[m] = pd.DataFrame({"T": tr.values, "Td": td.values}, index=hrs)
    return out

def climate_paths(D, region):
    """Past years' actual weather for the same calendar hours (fixed-date scenarios)."""
    hrs = pd.date_range(D, D + pd.Timedelta(hours=800), freq="h"); era = WX[region]; out = {}
    for k in range(1, N_CLIM + 1):
        sh = hrs - pd.DateOffset(years=k)
        x = era.reindex(sh)
        if x["T"].isna().mean() > 0.01: continue
        out[f"y-{k}"] = pd.DataFrame(x.interpolate(limit_direction="both").values, index=hrs, columns=["T", "Td"])
    return out

def fill_td(path, clim_dep):
    """Beyond 240 h GEFS has no humidity here: Td = T - climatological dew-point depression (region, month, hour)."""
    miss = path["Td"].isna()
    if miss.any():
        idx = path.index[miss]
        dep = clim_dep.reindex(list(zip(idx.month, idx.hour))).values
        path.loc[miss, "Td"] = path.loc[miss, "T"].values - dep
    return path

def fit_all(region, feat_all, y_all):
    """Monthly refits from Oct 2018 and the out-of-sample actual-weather residuals of each refit's own month."""
    refits = pd.date_range("2018-10-01", pd.Timestamp.now().normalize(), freq="MS")
    models = {}; resid = []
    for r in refits:
        lo, hi = r - pd.DateOffset(years=E.TRAIN_YEARS), r - pd.Timedelta(days=2)
        idx = feat_all.index[(feat_all.index >= lo) & (feat_all.index < hi)]
        y = y_all.reindex(idx).values
        if np.isfinite(y).sum() < 5000: continue
        models[r] = E.fit_models(feat_all.loc[idx], y)
        nxt = r + pd.offsets.MonthBegin()
        j = feat_all.index[(feat_all.index >= r) & (feat_all.index < nxt) & E.feat_ok(feat_all)]
        if len(j):
            p, _ = E.predict_combined(models[r], feat_all.loc[j])
            yy = y_all.reindex(j).values
            resid.append(pd.DataFrame({"utc": j, "rel": yy / p - 1}))
    return models, pd.concat(resid).dropna()

def run_region(region):
    t0 = time.time()
    d = dem[dem.region == region].set_index("utc").sort_index()
    y_all = d.demand.where(d.usable)
    era = WX[region]
    hist_end = era.index.max()
    dep = (era["T"] - era["Td"]); clim_dep = dep.groupby([era.index.month, era.index.hour]).mean()
    feat_all = E.add_features(era, region)
    cache = f"{OUT}/models_{region}.pkl"
    if os.path.exists(cache):
        models, res = pickle.load(open(cache, "rb"))
    else:
        models, res = fit_all(region, feat_all, y_all)
        pickle.dump((models, res), open(cache, "wb"))
    if os.environ.get("FIT_ONLY"): print(region, "fit only", round(time.time() - t0), "s", flush=True); return
    res["day"] = E.std_day(res.utc, region).values
    full = res.groupby("day").rel.count() == 24
    res = res[res.day.isin(full[full].index)].sort_values("utc")
    resid_days = {dd: g.rel.values for dd, g in res.groupby("day")}
    rday = pd.DatetimeIndex(sorted(resid_days))
    print(region, "refits", len(models), "resid days", len(rday), round(time.time() - t0), "s", flush=True)

    origins = [pd.Timestamp(os.path.basename(f)[5:13]) for f in sorted(glob.glob(f"{W}/dl/gefs/gefs_*.parquet"))]
    if os.environ.get("TEST_ORIGINS"): origins = origins[:int(os.environ["TEST_ORIGINS"])]; OUTP = f"{OUT}/test_paths_{region}.pkl"
    else: OUTP = f"{OUT}/paths_{region}.pkl"
    rec = []
    for D in origins:
        mk = [r for r in models if r <= D]
        if not mk: continue
        M = models[max(mk)]
        # issue day = local standard-time day of the 16:23 UTC issue; day 1 is the day after it
        day1 = E.std_day(D + pd.Timedelta(hours=ISSUE_H), region) + pd.Timedelta(days=1)
        days = pd.date_range(day1, periods=31, freq="D")
        off = -E.STD_OFFSET[E.TZNAME[region]]
        hrs_t = pd.date_range(day1 + pd.Timedelta(hours=off), periods=31 * 24, freq="h")   # UTC hours of the 31 local days
        # error correction input: combined model's relative error on actual weather, last 24 posted hours
        cut = D + pd.Timedelta(hours=ISSUE_H - 2)
        lastj = feat_all.index[(feat_all.index >= cut - pd.Timedelta(hours=24)) & (feat_all.index < cut)]
        if len(lastj) == 24 and np.isfinite(y_all.reindex(lastj)).all():
            p, _ = E.predict_combined(M, feat_all.loc[lastj]); e_last = float(np.mean(y_all.reindex(lastj).values / p - 1))
        else:
            e_last = np.nan
        hist = era[(era.index < D) & (era.index >= D - pd.Timedelta(hours=72))]
        paths = {}
        gp = gefs_paths(D, region)
        if gp is None: continue
        for k, v in gp.items(): paths[("ens", k)] = v
        for k, v in climate_paths(D, region).items(): paths[("clim", k)] = v
        # residual pool for this origin: prior 3 years, within 45 days of day of year, before D-2
        ok = (rday < D - pd.Timedelta(days=2)) & (rday >= D - pd.DateOffset(years=3))
        cand = rday[ok]
        for kind_name, wx in paths.items():
            wx = fill_td(wx.copy(), clim_dep)
            f = E.add_features(wx.reindex(hrs_t), region, wx_hist=pd.concat([hist, wx[wx.index < hrs_t[0]]]))
            if f[["T", "Td"]].isna().any().any(): continue
            pred, P = E.predict_combined(M, f)
            pred = pred.reshape(31, 24); P = P.reshape(4, 31, 24)
            for di, td in enumerate(days):
                dd = np.abs(((cand.dayofyear - td.dayofyear + 183) % 366) - 183)
                pool = cand[dd <= 45]
                pick = rng.choice(len(pool), R_DRAWS, replace=len(pool) < R_DRAWS) if len(pool) else []
                blocks = np.vstack([resid_days[pool[i]] for i in pick]) if len(pool) else np.zeros((1, 24))
                sims = pred[di][None, :] * (1 + blocks)
                rec.append((D, region, di + 1, td, kind_name[0], kind_name[1], float(pred[di].sum()), float(pred[di].max()),
                            *[float(P[m, di].sum()) for m in range(4)],
                            sims.sum(1).astype("float32").tolist(), sims.max(1).astype("float32").tolist(), e_last))
    cols = ["origin", "region", "lead", "day", "kind", "path", "pt_total", "pt_peak", "m_vanilla", "m_recency", "m_additive", "m_gbm",
            "sim_total", "sim_peak", "e_last"]
    out = pd.DataFrame(rec, columns=cols)
    out.to_pickle(OUTP)
    print(region, "origins", out.origin.nunique(), "rows", len(out), round(time.time() - t0), "s", flush=True)

if __name__ == "__main__":
    for r in REG: run_region(r)
