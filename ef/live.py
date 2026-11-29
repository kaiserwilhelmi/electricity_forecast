"""Daily 31-day forecast. Run once a day at 16:23 UTC by GitHub Actions; the result is frozen in forecasts/ and its
SHA-256 is added to forecasts/record.csv. Every rule follows the backtest (see README); only the inputs are live:
all 31 GEFS members instead of 11, and the D run's steps 0-21 for the issue day's hours instead of ERA5. The run stops
with a non-zero exit, freezing nothing, if any GEFS file is missing, any region has fewer than 29 complete members, any quantile is not finite,
or weather ends before D 12Z, so the 18:23 UTC retry can run.

Usage: python -m ef.live [YYYY-MM-DD]   (default: today in UTC)"""
import sys, os, json, glob, hashlib, subprocess, time, numpy as np, pandas as pd
from . import core as E, bench as B, demand as DM, weather as WX

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ISSUE_H, R_DRAWS, N_CLIM = 16, 8, 10
METHOD = "v1-no-correction"   # the recent-error correction rarely has its hours live; see README
MIN_MEMBERS = 29
TUNED = json.load(open(f"{ROOT}/data/static/tuned.json")); PHI = TUNED["phi"]; WMAP = TUNED["w"]
BIAS = {k: pd.read_parquet(f"{ROOT}/data/static/{k}.parquet") for k in ("gefs_bias", "gefs_bias_hour", "gefs_bias_td")}
RDIR = f"{ROOT}/data/resid"

def load_resid():
    return pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{RDIR}/*.parquet"))], ignore_index=True)

def save_resid(new, region):
    for (y, mo), g in new.groupby([new.utc.dt.year, new.utc.dt.month]):
        f = f"{RDIR}/{y}-{mo:02d}.parquet"
        old = pd.read_parquet(f) if os.path.exists(f) else g.iloc[:0]
        x = pd.concat([old[~((old.region == region) & old.utc.isin(g.utc))], g]).sort_values(["region", "utc"])
        x.to_parquet(f, index=False, compression="zstd")

def fit_for(refit, feat, y):
    lo, hi = refit - pd.DateOffset(years=E.TRAIN_YEARS), refit - pd.Timedelta(days=2)
    idx = feat.index[(feat.index >= lo) & (feat.index < hi)]
    return E.fit_models(feat.loc[idx], y.reindex(idx).values)

def climate_paths(D, era):
    hrs = pd.date_range(D, D + pd.Timedelta(hours=800), freq="h"); out = {}
    for k in range(1, N_CLIM + 1):
        x = era.reindex(hrs - pd.DateOffset(years=k))
        if x["T"].isna().mean() > 0.01: continue
        out[f"y-{k}"] = pd.DataFrame(x.interpolate(limit_direction="both").values, index=hrs, columns=["T", "Td"])
    return out

def fill_td(path, clim_dep):
    miss = path["Td"].isna()
    if miss.any():
        idx = path.index[miss]; path.loc[miss, "Td"] = path.loc[miss, "T"].values - clim_dep.reindex(list(zip(idx.month, idx.hour))).values
    return path

def run_region(region, D, dem, wx, recs, resid_all, cal):
    t0 = time.time()
    d = dem[dem.region == region].set_index("utc").sort_index(); y_all = d.demand.where(d.usable)
    era = wx[region]; dep = era["T"] - era["Td"]; clim_dep = dep.groupby([era.index.month, era.index.hour]).mean()
    feat_all = E.add_features(era, region)
    refit = D.replace(day=1); prev = refit - pd.offsets.MonthBegin()
    M = fit_for(refit, feat_all, y_all)
    # out-of-sample residuals of last month's and this month's model on actual weather (refreshed every run)
    for r, mod in ((prev, fit_for(prev, feat_all, y_all)), (refit, M)):
        j = feat_all.index[(feat_all.index >= r) & (feat_all.index < r + pd.offsets.MonthBegin()) & E.feat_ok(feat_all)]
        j = j[np.isfinite(y_all.reindex(j).values)]
        if len(j):
            p, _ = E.predict_combined(mod, feat_all.loc[j])
            save_resid(pd.DataFrame({"utc": j, "rel": (y_all.reindex(j).values / p - 1).astype("float32"), "region": region}), region)
    res = load_resid(); res = res[res.region == region].copy()
    res["day"] = E.std_day(res.utc, region).values
    full = res.groupby("day").rel.count() == 24; res = res[res.day.isin(full[full].index)].sort_values("utc")
    resid_days = {dd: g.rel.values for dd, g in res.groupby("day")}; rday = pd.DatetimeIndex(sorted(resid_days))
    day1 = E.std_day(D + pd.Timedelta(hours=ISSUE_H), region) + pd.Timedelta(days=1)
    days = pd.date_range(day1, periods=31, freq="D")
    hrs_t = pd.date_range(day1 - pd.Timedelta(hours=E.STD_OFFSET[E.TZNAME[region]]), periods=31 * 24, freq="h")
    cut = D + pd.Timedelta(hours=ISSUE_H - 2)
    lastj = feat_all.index[(feat_all.index >= cut - pd.Timedelta(hours=24)) & (feat_all.index < cut)]
    e_last = np.nan
    if len(lastj) == 24 and np.isfinite(y_all.reindex(lastj)).all():
        p, _ = E.predict_combined(M, feat_all.loc[lastj]); e_last = float(np.mean(y_all.reindex(lastj).values / p - 1))
    e_seen = None if np.isnan(e_last) else round(e_last, 5)
    if METHOD == "v1-no-correction": e_last = np.nan   # the label must hold even on a day the hours happen to be there
    hist = era[(era.index < D) & (era.index >= D - pd.Timedelta(hours=72))]
    paths = {("ens", k): v for k, v in WX.member_paths(recs, D, region, BIAS["gefs_bias"], BIAS["gefs_bias_hour"], BIAS["gefs_bias_td"]).items()}
    paths.update({("clim", k): v for k, v in climate_paths(D, era).items()})
    rng = np.random.default_rng(int(D.strftime("%Y%m%d")) * 100 + E.REGIONS.index(region))
    cand = rday[(rday < D - pd.Timedelta(days=2)) & (rday >= D - pd.DateOffset(years=3))]
    sims = {m: [[] for _ in days] for m in ("total", "peak")}; kinds = []; used = {"ens": 0, "clim": 0}
    for (kind, name), w in paths.items():
        w = fill_td(w.copy(), clim_dep)
        f = E.add_features(w.reindex(hrs_t), region, wx_hist=pd.concat([hist, w[w.index < hrs_t[0]]]))
        if f[["T", "Td"]].isna().any().any(): continue
        pred, _ = E.predict_combined(M, f); pred = pred.reshape(31, 24)
        kinds.append(kind); used[kind] += 1
        for di, td in enumerate(days):
            dd = np.abs(((cand.dayofyear - td.dayofyear + 183) % 366) - 183); pool = cand[dd <= 45]
            pick = rng.choice(len(pool), R_DRAWS, replace=len(pool) < R_DRAWS) if len(pool) else []
            blocks = np.vstack([resid_days[pool[i]] for i in pick]) if len(pool) else np.zeros((1, 24))
            s = pred[di][None, :] * (1 + blocks)
            sims["total"][di].append(s.sum(1)); sims["peak"][di].append(s.max(1))
    act, opd = B.actual_daily(dem, region)
    _, bm = B.benchmarks(region, D, act)
    out = []
    for di, td in enumerate(days):
        lead = di + 1; rec = {"d": td.strftime("%Y-%m-%d"), "lead": lead, "holx": bool(B.holx(td))}
        for m in ("total", "peak"):
            q = B.mix_quantiles(sims[m][di], kinds, e_last, lead, PHI, WMAP[B.bucket_of(lead)])
            qp = B.mix_quantiles(sims[m][di], kinds, e_last, lead, PHI, 0.0)
            k = B.calib_k(cal, D, m, lead, td)
            rnd = lambda v: [round(float(x), 1) for x in v]
            rec[m] = {"q_raw": rnd(q), "k": k, "q": rnd(B.scale(q, k)), "pastwx": rnd(qp),
                      "normal": None if not np.isfinite(bm[m]["normal"][di]) else round(float(bm[m]["normal"][di]), 1),
                      "normal_raw": None if not np.isfinite(bm[m]["normal_raw"][di]) else round(float(bm[m]["normal_raw"][di]), 1),
                      "flat_week": None if not np.isfinite(bm[m]["flat_week"][di]) else round(float(bm[m]["flat_week"][di]), 1)}
        out.append(rec)
    print(region, "paths", used, "e_last", None if np.isnan(e_last) else round(e_last, 4), round(time.time() - t0), "s", flush=True)
    return {"name": E.NAMES[region], "tz": E.TZNAME[region], "e_last": None if np.isnan(e_last) else round(e_last, 5), "e_last_available": e_seen,
            "paths": used, "resid_days": int(len(cand)), "days": out}

def cal_table(dem):
    """Calibration rows: backtest forecasts plus every frozen live forecast, with the actual where it is known."""
    bt = pd.read_parquet(f"{ROOT}/data/static/cal_backtest.parquet")
    live = []
    for f in sorted(glob.glob(f"{ROOT}/forecasts/*/*.json")):
        F = json.load(open(f))
        for reg, r in F["regions"].items():
            for x in r["days"]:
                for m in ("total", "peak"):
                    q = np.array(x[m]["q_raw"], float)
                    live.append((pd.Timestamp(F["origin"]), reg, x["lead"], pd.Timestamp(x["d"]), m, q[9], np.log(q[1] / q[9]), np.log(q[17] / q[9])))
    cr = bt[["origin", "region", "lead", "day", "measure", "med", "l10", "l90"]]
    if live: cr = pd.concat([cr, pd.DataFrame(live, columns=cr.columns)], ignore_index=True)
    ys = {}
    for reg in E.REGIONS:
        a, _ = B.actual_daily(dem, reg); ys[reg] = a
    cr["y"] = [ys[r][m].get(d, np.nan) for r, m, d in zip(cr.region, cr.measure, cr.day)]
    cr = cr.dropna(subset=["y"]).copy()
    cr["ly"] = np.log(cr.y / cr.med); cr["bucket"] = cr.lead.map(B.bucket_of); cr["holx"] = cr.day.map(B.holx)
    return cr

def main(D=None):
    D = pd.Timestamp(D or pd.Timestamp.now("UTC").tz_localize(None).normalize())
    t0 = time.time(); log = {"started_utc": pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M:%S")}
    _, log["eia_files"] = DM.update(D + pd.Timedelta(hours=ISSUE_H, minutes=23))
    log["era5_hours_added"] = WX.update_era5(); log["analysis_hours"] = WX.update_analysis(D)
    log["era5_through"] = str(WX.last_hour("era5"))
    recs, log["gefs"] = WX.gefs_members(D)
    if log["gefs"]["missing"]: fail(f"{log['gefs']['missing']} of {log['gefs']['requested']} GEFS files could not be read")
    print("inputs ready", round(time.time() - t0), "s", log["gefs"], flush=True)
    dem = DM.load(D - pd.DateOffset(years=6)); wx = WX.load()
    cal = cal_table(dem)
    an_last = min(w.index.max() for w in wx.values())
    if an_last < D + pd.Timedelta(hours=12): fail(f"weather ends {an_last}, before {D:%Y-%m-%d} 12:00 UTC")
    regions = {reg: run_region(reg, D, dem, wx, recs, None, cal) for reg in E.REGIONS}
    check(regions)
    nulls = [r for r, x in regions.items() if x["e_last"] is None]
    if nulls: print(f"::warning::recent-error correction not applied (e_last null) in {len(nulls)} of {len(regions)} regions: {' '.join(nulls)}; its 24 hours were posted in {sum(x['e_last_available'] is not None for x in regions.values())}", flush=True)
    run = {k: os.environ.get(v) for k, v in (("run_id", "GITHUB_RUN_ID"), ("event", "GITHUB_EVENT_NAME"), ("workflow_sha", "GITHUB_SHA"))}
    run["trigger"] = "scheduled" if run["event"] == "schedule" else "manual"
    sha = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
    F = {"origin": D.strftime("%Y-%m-%d"), "issued_utc": pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M"), "code_commit": sha,
         "members": len({r[0] for r in recs}), "settings": {"phi": PHI, "w": WMAP, "quantiles": [float(q) for q in E.QUANTILES]},
         "units": {"total": "MWh", "peak": "MW"}, "method": METHOD, "run": run, "e_last_null": nulls, "inputs": log, "regions": regions}
    os.makedirs(f"{ROOT}/forecasts/{D:%Y}", exist_ok=True)
    path = f"{ROOT}/forecasts/{D:%Y}/{D:%Y-%m-%d}.json"
    if os.path.exists(path): raise SystemExit(f"{path} already exists: a frozen forecast is never overwritten")
    body = json.dumps(F, separators=(",", ":"), default=float, allow_nan=False).encode()
    open(path, "wb").write(body)
    rec = f"{ROOT}/forecasts/record.csv"; new = not os.path.exists(rec)
    with open(rec, "a") as fh:
        if new: fh.write("origin,issued_utc,file,sha256,bytes\n")
        fh.write(f"{F['origin']},{F['issued_utc']},{os.path.relpath(path, ROOT)},{hashlib.sha256(body).hexdigest()},{len(body)}\n")
    runs(F["origin"], F["issued_utc"], "made", METHOD, run, hashlib.sha256(body).hexdigest())
    print("wrote", path, "sha256", hashlib.sha256(body).hexdigest(), round(time.time() - t0), "s")
    summ = os.environ.get("GITHUB_STEP_SUMMARY")
    if summ:
        with open(summ, "a") as fh:
            fh.write(f"Forecast {F['origin']} frozen. SHA-256 `{hashlib.sha256(body).hexdigest()}`. Method {METHOD}. "
                     f"Correction missing in {len(nulls)} of {len(regions)} regions.\n")

def fail(msg):
    print(f"::error::{msg}", flush=True); raise SystemExit(1)

def check(regions):
    """Nothing is frozen unless every region ran on enough complete members and every quantile is finite."""
    for reg, r in regions.items():
        if r["paths"]["ens"] < MIN_MEMBERS: fail(f"{reg}: {r['paths']['ens']} complete weather members, need {MIN_MEMBERS}")
        if len(r["days"]) != 31: fail(f"{reg}: {len(r['days'])} days")
        for x in r["days"]:
            for m in ("total", "peak"):
                for key in ("q", "q_raw", "pastwx"):
                    q = np.array(x[m][key], float)
                    if len(q) != 19 or not np.isfinite(q).all() or (np.diff(q) < 0).any(): fail(f"{reg} {x['d']} {m} {key}: bad quantiles")

def runs(origin, issued, status, method, run, sha):
    """forecasts/runs.csv: one row per scheduled or manual run that made or missed a forecast (record.csv stays as is)."""
    f = f"{ROOT}/forecasts/runs.csv"; new = not os.path.exists(f)
    with open(f, "a") as fh:
        if new: fh.write("origin,issued_utc,status,method,trigger,event,run_id,workflow_sha,sha256\n")
        fh.write(",".join(str(v or "") for v in (origin, issued, status, method, run.get("trigger"), run.get("event"), run.get("run_id"), run.get("workflow_sha"), sha)) + "\n")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
