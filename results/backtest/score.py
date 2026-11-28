"""Stage B of the backtest: benchmarks, tuning of the two blend settings on TUNING origins only, and scoring.
Periods (plan rev 14): tuning = origins Oct 2020 - Dec 2023; held-out backtest = origins Jan 2024 to the last
origin whose 31 days are all known. Held-out results are computed once with the settings frozen from tuning.

Tuned settings (both chosen on tuning origins, pooled across regions):
  phi: decay of the recent-error correction, adjustment = e_last * phi**lead_day
  w(bucket): share of weight on GEFS paths vs past-years paths, buckets 1-7, 8-14, 15-21, 22-31
Scores: median absolute % error; average pinball loss over 19 quantiles (scaled by actual); interval score of the
10-90 band; coverage of 10-90 and 5-95 bands with block-bootstrap intervals and band width.
Significance: Diebold-Mariano on per-origin loss differences averaged over regions and the bucket's leads,
HAC variance with h-1 lags (h = bucket's longest lead in weeks), Harvey-Leybourne-Newbold correction, Holm across
the pre-named tests and across regions."""
import sys, os, glob, json, numpy as np, pandas as pd
from scipy import stats
import elec as E

W = sys.argv[1]; BT = f"{W}/bt"
Q = E.QUANTILES
TUNE = (pd.Timestamp("2020-10-01"), pd.Timestamp("2023-12-31"))
HOLD0 = pd.Timestamp("2024-01-01")
BUCKETS = {"1-7": (1, 7), "8-14": (8, 14), "15-21": (15, 21), "22-31": (22, 31)}
REPORT = {"day 1": (1, 1), "days 2-7": (2, 7), "days 8-14": (8, 14), "days 15-31": (15, 31)}

# ------------------------------------------------------------------ actuals and benchmarks
dem = pd.read_parquet(f"{W}/dl/region_hourly.parquet")
def actual_daily(region):
    d = dem[dem.region == region].set_index("utc").sort_index()
    y = d.demand.where(d.usable)
    a = E.daily(y.dropna(), region)
    op = d.op_fcst.where(d.op_usable)
    o = E.daily(op.dropna(), region)
    return a, o

def benchmarks(region, origins, act, opd):
    """Point forecasts of the three simple benchmarks for every origin and lead (no model, no weather)."""
    rows = []
    for D in origins:
        day0 = E.std_day(D + pd.Timedelta(hours=16), region)   # issue day (16:23 UTC), incomplete at issue time
        lastwk = pd.date_range(day0 - pd.Timedelta(days=7), periods=7, freq="D")
        lw = act.reindex(lastwk)
        last28 = pd.date_range(day0 - pd.Timedelta(days=28), periods=28, freq="D")
        def normal(days, col):
            vals = []
            for k in range(1, 6):
                vals.append(act[col].reindex(days - pd.Timedelta(days=364 * k)).values)
            v = np.vstack(vals); n = np.isfinite(v).sum(0)
            return np.where(n >= 3, np.nanmean(np.where(np.isfinite(v), v, np.nan), 0), np.nan)
        for col in ("total", "peak"):
            n28 = normal(last28, col); a28 = act[col].reindex(last28).values
            ok = np.isfinite(n28) & np.isfinite(a28)
            scale = a28[ok].sum() / n28[ok].sum() if ok.sum() >= 20 else np.nan
            days = pd.date_range(day0 + pd.Timedelta(days=1), periods=31, freq="D")
            nf = normal(days, col) * scale
            for i, td in enumerate(days):
                same = lw[col].values[[j for j in range(7) if lastwk[j].dayofweek == td.dayofweek][0]]
                opv = opd[col].get(td, np.nan) if i == 0 else np.nan
                rows.append((D, i + 1, td, col, same, nf[i], opv))
    return pd.DataFrame(rows, columns=["origin", "lead", "day", "measure", "flat_week", "normal", "operator"])

def empirical_ranges(bm, act, col_name, measure):
    """Ranges for a benchmark from its own past log errors: same lead bucket, target days before the origin, last 3 years."""
    b = bm[bm.measure == measure].copy().reset_index(drop=True)
    b["y"] = act[measure].reindex(b.day).values
    b["logerr"] = np.log(b.y / b[col_name])
    b["bucket"] = pd.cut(b.lead, [0, 7, 14, 21, 31], labels=list(BUCKETS)).astype(str)
    out = np.full((len(b), len(Q)), np.nan)
    hist = b.dropna(subset=["logerr"])
    qcache = {}
    for bk, hb in hist.groupby("bucket"):
        hb = hb.sort_values("day"); days = hb.day.values; le = hb.logerr.values
        for o in b.origin.unique():
            lo = np.searchsorted(days, np.datetime64(o - pd.DateOffset(years=3)), "left")
            hi = np.searchsorted(days, np.datetime64(o), "left")
            if hi - lo >= 30: qcache[(o, bk)] = np.quantile(le[lo:hi], Q)
    for i, (o, bk, f) in enumerate(zip(b.origin.values, b.bucket.values, b[col_name].values)):
        qq = qcache.get((pd.Timestamp(o), bk))
        if qq is not None and np.isfinite(f):
            out[i] = f * np.exp(qq)
    return b, out

# ------------------------------------------------------------------ our forecast quantiles
def model_quantiles(p, measure, phi, w_by_lead, kinds=("ens", "clim")):
    """p: rows of one (origin, region, lead) group. Weighted mixture of path simulations."""
    sim = np.vstack(p[f"sim_{measure}"].values).astype(float)          # paths x draws
    adj = 1 + np.nan_to_num(p.e_last.values[0]) * phi ** p.lead.values[0]
    sim = sim * adj
    kind = p.kind.values
    w = w_by_lead(p.lead.values[0])
    wk = {"ens": w, "clim": 1 - w}
    if kinds == ("clim",): wk = {"ens": 0.0, "clim": 1.0}
    weights = np.array([wk[k] / max((kind == k).sum(), 1) for k in kind])
    if weights.sum() == 0: return np.full(len(Q), np.nan)
    ww = np.repeat(weights[:, None], sim.shape[1], 1).ravel()
    return E.wquantile(sim.ravel(), ww, Q)

def pinball(qv, y):
    d = y - qv
    return np.mean(np.maximum(Q * d, (Q - 1) * d))

def interval_score(l, u, y, alpha=0.2):
    return (u - l) + 2 / alpha * (l - y) * (y < l) + 2 / alpha * (y - u) * (y > u)

def build_table(phi, wmap, regions, origins_filter=None):
    """All forecast quantiles for our model and the past-years-weather benchmark."""
    rows = []
    for reg in regions:
        P = pd.read_pickle(f"{BT}/paths_{reg}.pkl")
        if origins_filter is not None: P = P[origins_filter(P.origin)]
        for (o, lead), p in P.groupby(["origin", "lead"]):
            for measure in ("total", "peak"):
                qm = model_quantiles(p, measure, phi, lambda L: wmap[bucket_of(L)])
                qc = model_quantiles(p, measure, phi, lambda L: 0.0, kinds=("clim",))
                rows.append((reg, o, lead, p.day.values[0], measure, qm, qc))
    return pd.DataFrame(rows, columns=["region", "origin", "lead", "day", "measure", "q_model", "q_pastwx"])

def bucket_of(L):
    for k, (a, b) in BUCKETS.items():
        if a <= L <= b: return k

def tune(regions):
    """Grid search on tuning origins only. phi first (median error days 1-7, w=1), then w per bucket (pinball)."""
    is_tune = lambda o: (o >= TUNE[0]) & (o <= TUNE[1])
    acts = {r: actual_daily(r)[0] for r in regions}
    res_phi = {}
    for phi in (0.0, 0.25, 0.5, 0.7, 0.85):
        t = build_table(phi, {k: 1.0 for k in BUCKETS}, regions, is_tune)
        t = t[(t.lead <= 7) & (t.measure == "total")]
        y = np.array([acts[r]["total"].get(d, np.nan) for r, d in zip(t.region, t.day)])
        med = np.array([q[9] for q in t.q_model])
        res_phi[phi] = float(np.nanmean(np.abs(med / y - 1)))
    phi = min(res_phi, key=res_phi.get)
    res_w = {}
    tabs = {}
    for w in (0.0, 0.25, 0.5, 0.75, 1.0):
        t = build_table(phi, {k: w for k in BUCKETS}, regions, is_tune)
        t["y"] = [acts[r][m].get(d, np.nan) for r, m, d in zip(t.region, t.measure, t.day)]
        t = t.dropna(subset=["y"]); t["bucket"] = t.lead.map(bucket_of)
        t["pin"] = [pinball(q, y) / y for q, y in zip(t.q_model, t.y)]
        res_w[w] = t[t.measure == "total"].groupby("bucket").pin.mean()
    rw = pd.DataFrame(res_w)
    wmap = {b: float(rw.loc[b].idxmin()) for b in BUCKETS}
    return phi, wmap, res_phi, rw

if __name__ == "__main__":
    regions = [r for r in E.REGIONS if os.path.exists(f"{BT}/paths_{r}.pkl")]
    phi, wmap, res_phi, rw = tune(regions)
    json.dump({"phi": phi, "w": wmap, "phi_grid": res_phi, "w_grid": rw.round(6).to_dict()}, open(f"{BT}/tuned.json", "w"), indent=1, default=str)
    print("phi", phi, res_phi); print(rw.round(5)); print("w", wmap)
