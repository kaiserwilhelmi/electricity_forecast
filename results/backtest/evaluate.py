"""Score tuning and held-out periods with the settings frozen in bt/tuned.json. Run once for the held-out period.
Outputs bt/scores_*.csv and bt/tests.csv, and a JSON summary for the page."""
import sys, os, json, numpy as np, pandas as pd
from scipy import stats
import elec as E, score as S

W = sys.argv[1]; BT = f"{W}/bt"
cfg = json.load(open(f"{BT}/tuned.json")); phi = cfg["phi"]; wmap = cfg["w"]
regions = [r for r in E.REGIONS if os.path.exists(f"{BT}/paths_{r}.pkl")]
Q = E.QUANTILES; i10, i90, i05, i95, i50 = 1, 17, 0, 18, 9
rows = []
for reg in regions:
    act, opd = S.actual_daily(reg)
    t = S.build_table(phi, wmap, [reg])
    origins = sorted(pd.read_pickle(f"{BT}/paths_{reg}.pkl").origin.unique())
    allo = pd.date_range("2016-06-01", max(origins), freq="W-WED")
    bm = S.benchmarks(reg, allo, act, opd)
    for measure in ("total", "peak"):
        b = bm[bm.measure == measure].set_index(["origin", "lead"])
        rng = {}
        for col in ("flat_week", "normal"):
            bb, qq = S.empirical_ranges(bm, act, col, measure)
            rng[col] = pd.Series(list(qq), index=pd.MultiIndex.from_arrays([bb.origin, bb.lead]))
        tm = t[t.measure == measure]
        for _, r in tm.iterrows():
            y = act[measure].get(r.day, np.nan)
            if not np.isfinite(y): continue
            key = (r.origin, r.lead)
            rec = dict(region=reg, origin=r.origin, lead=r.lead, day=r.day, measure=measure, y=y)
            for name, q in (("model", r.q_model), ("pastwx", r.q_pastwx), ("flat_week", rng["flat_week"].get(key)), ("normal", rng["normal"].get(key))):
                if q is None or not np.all(np.isfinite(q)): rec[f"{name}_ok"] = False; continue
                rec[f"{name}_ok"] = True
                rec[f"{name}_med"] = q[i50]; rec[f"{name}_ape"] = abs(q[i50] / y - 1)
                rec[f"{name}_pin"] = S.pinball(q, y) / y
                rec[f"{name}_is"] = S.interval_score(q[i10], q[i90], y) / y
                rec[f"{name}_c80"] = q[i10] <= y <= q[i90]; rec[f"{name}_c90"] = q[i05] <= y <= q[i95]
                rec[f"{name}_w80"] = (q[i90] - q[i10]) / y
            op = b["operator"].get(key, np.nan) if r.lead == 1 else np.nan
            rec["operator_ok"] = bool(np.isfinite(op))
            if np.isfinite(op): rec["operator_med"] = op; rec["operator_ape"] = abs(op / y - 1)
            rows.append(rec)
    print(reg, "scored", flush=True)
sc = pd.DataFrame(rows)
sc["period"] = np.where(sc.origin < S.HOLD0, np.where(sc.origin >= S.TUNE[0], "tuning", "pre"), "held-out")
sc.to_pickle(f"{BT}/scores.pkl")

def grp(L):
    for k, (a, b) in S.REPORT.items():
        if a <= L <= b: return k
sc["group"] = sc.lead.map(grp)
METHODS = ["model", "pastwx", "flat_week", "normal"]
def summarize(d):
    out = {}
    both = d[[f"{m}_ok" for m in METHODS]].all(1)   # compare only targets every method covers
    dd = d[both]
    out["n"] = len(dd)
    for m in METHODS:
        out[f"{m}_mape"] = 100 * dd[f"{m}_ape"].mean(); out[f"{m}_pin"] = 100 * dd[f"{m}_pin"].mean()
        out[f"{m}_cov80"] = 100 * dd[f"{m}_c80"].mean(); out[f"{m}_cov90"] = 100 * dd[f"{m}_c90"].mean()
        out[f"{m}_width80"] = 100 * dd[f"{m}_w80"].mean()
    o = dd[dd.operator_ok.astype(bool)] if "operator_ok" in dd else dd.iloc[:0]
    if len(o):
        out["n_operator"] = len(o); out["operator_mape"] = 100 * o.operator_ape.mean(); out["model_mape_on_operator_days"] = 100 * o.model_ape.mean()
    return pd.Series(out)
tab = sc.groupby(["period", "measure", "group"]).apply(summarize, include_groups=False)
tab.to_csv(f"{BT}/summary_by_lead.csv"); print(tab.round(2).to_string())
reg_tab = sc[sc.period == "held-out"].groupby(["measure", "region", "group"]).apply(summarize, include_groups=False)
reg_tab.to_csv(f"{BT}/summary_by_region.csv")

# ---------------- coverage intervals: block bootstrap over origins (blocks of 5 weeks)
def boot_cov(d, col, B=1000, block=5, seed=1):
    o = np.array(sorted(d.origin.unique())); r = np.random.default_rng(seed)
    by = d.groupby("origin")[col].agg(["sum", "count"]).reindex(o)
    vals = []
    nb = int(np.ceil(len(o) / block))
    for _ in range(B):
        st = r.integers(0, max(len(o) - block, 1), nb); idx = np.concatenate([np.arange(s, s + block) for s in st])[:len(o)]
        s = by.iloc[idx]; vals.append(s["sum"].sum() / s["count"].sum())
    return np.percentile(vals, [2.5, 97.5]) * 100

# ---------------- Diebold-Mariano with HAC and HLN, pooled across regions
def dm(series, h):
    d = np.asarray(series, float); d = d[np.isfinite(d)]; T = len(d)
    if T < 20: return np.nan, np.nan, T
    m = d.mean(); g = [np.mean((d[k:] - m) * (d[:T - k] - m)) for k in range(h)]
    v = (g[0] + 2 * sum(g[1:])) / T
    if v <= 0: v = g[0] / T
    stat = m / np.sqrt(v)
    k = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T); stat *= k
    p = 2 * stats.t.sf(abs(stat), T - 1)
    return m, p, T
tests = []
ho = sc[sc.period == "held-out"]
for measure in ("total", "peak"):
    for g, (a, b) in S.REPORT.items():
        h = max(1, int(np.ceil(b / 7)))
        d = ho[(ho.measure == measure) & (ho.group == g)]
        for bench in ("pastwx", "flat_week", "normal"):
            dd = d[d.model_ok & d[f"{bench}_ok"]]
            s = (dd.model_pin - dd[f"{bench}_pin"]).groupby(dd.origin).mean()   # <0 = we are better
            m, p, T = dm(s.values, h)
            tests.append(dict(measure=measure, group=g, benchmark=bench, loss="pinball", mean_diff_pct=100 * m, p=p, origins=T, region="pooled"))
            for reg, dr in dd.groupby("region"):
                s = (dr.model_pin - dr[f"{bench}_pin"]).groupby(dr.origin).mean(); m, p, T = dm(s.values, h)
                tests.append(dict(measure=measure, group=g, benchmark=bench, loss="pinball", mean_diff_pct=100 * m, p=p, origins=T, region=reg))
        if g == "day 1":
            dd = d[d.operator_ok.astype(bool)]
            s = (dd.model_ape - dd.operator_ape).groupby(dd.origin).mean(); m, p, T = dm(s.values, 1)
            tests.append(dict(measure=measure, group=g, benchmark="operator", loss="abs % error", mean_diff_pct=100 * m, p=p, origins=T, region="pooled"))
tt = pd.DataFrame(tests)
def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for rank, i in enumerate(o):
        run = max(run, min(1, (len(p) - rank) * p[i])); adj[i] = run
    return adj
pooled = tt.region == "pooled"
tt.loc[pooled, "p_holm"] = holm(tt.loc[pooled, "p"].fillna(1).values)
for (m, g, b), idx in tt[~pooled].groupby(["measure", "group", "benchmark"]).groups.items():
    tt.loc[idx, "p_holm"] = holm(tt.loc[idx, "p"].fillna(1).values)
tt.to_csv(f"{BT}/tests.csv", index=False)
print(tt[pooled].round(4).to_string())
cov = []
for per in ("tuning", "held-out"):
    for measure in ("total", "peak"):
        for g in S.REPORT:
            d = sc[(sc.period == per) & (sc.measure == measure) & (sc.group == g) & sc.model_ok]
            lo, hi = boot_cov(d, "model_c80"); lo9, hi9 = boot_cov(d, "model_c90")
            cov.append(dict(period=per, measure=measure, group=g, cov80=100 * d.model_c80.mean(), cov80_lo=lo, cov80_hi=hi,
                            cov90=100 * d.model_c90.mean(), cov90_lo=lo9, cov90_hi=hi9, width80=100 * d.model_w80.mean(), n=len(d)))
cv = pd.DataFrame(cov); cv.to_csv(f"{BT}/coverage.csv", index=False); print(cv.round(1).to_string())
