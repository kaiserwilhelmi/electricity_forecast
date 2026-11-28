"""Range calibration (v4: v3 plus a separate widening for holidays and the day after; v3 kept as calibrate_v3_noholiday.py, v2 as calibrate_v2_region_shift.py). Held-out 10-90 coverage came out at 77-80% (target 80%), and day-1 peaks at 75%.
Fix: scale each forecast's spread around its median, q_k = median * (q / median) ** k, with k chosen at each origin
from the previous 52 weeks of forecasts whose target days are already known at that origin (by region, measure and
lead bucket), minimising average pinball loss. v1 pooled k across regions and came out near 1, because the misses are
region level biases (SE under, TEX over), so v2 first shifts all quantiles by the median past log error, then fits k. Uses only information available at the issue time,
so it can run unchanged in the live job. Before any history exists (first 52 weeks of tuning), k = 1."""
import sys, os, json, numpy as np, pandas as pd
from multiprocessing import Pool
W = sys.argv[1]
import score as S, elec as E
BT = f"{W}/bt"; Q = E.QUANTILES
cfg = json.load(open(f"{BT}/tuned.json")); phi = cfg["phi"]; wmap = cfg["w"]
K = np.round(np.arange(0.7, 3.01, 0.05), 2)

def one(reg):
    t = S.build_table(phi, wmap, [reg]); a = S.actual_daily(reg)[0]
    t["y"] = [a[m].get(d, np.nan) for m, d in zip(t.measure, t.day)]
    return t

if __name__ == "__main__":
    qt = f"{BT}/qtable.pkl"
    if os.path.exists(qt): t = pd.read_pickle(qt)
    else:
        with Pool(4) as p: t = pd.concat(p.map(one, E.REGIONS), ignore_index=True)
        t.to_pickle(qt)
    t = t.dropna(subset=["y"]).reset_index(drop=True)
    t["bucket"] = t.lead.map(S.bucket_of)
    q = np.vstack(t.q_model.values); med = q[:, [9]]; lr = np.log(q / med); y = t.y.values[:, None]
    # pinball (scaled by actual) of every row under every k
    pin = np.empty((len(t), len(K)))
    for j, k in enumerate(K):
        qk = med * np.exp(k * lr); d = y - qk
        pin[:, j] = np.mean(np.maximum(Q * d, (Q - 1) * d), 1) / y[:, 0]
    # v3: pooled across regions by measure and lead bucket; k = smallest value whose 10-90 band covered at least 80%
    # of the past 52 weeks' known targets (a rolling conformal-style widening). No level shift (v2 showed past
    # regional biases do not persist).
    t["kopt"] = 1.0; t["shift"] = 0.0
    lo = med * np.exp(K[None, :] * lr[:, [1]]); hi = med * np.exp(K[None, :] * lr[:, [17]])
    cov = (lo <= y) & (y <= hi)                                   # rows x K
    origins = np.array(sorted(t.origin.unique()))
    for (m, b), g in t.groupby(["measure", "bucket"]):
        days = g.day.values; idx = g.index.values; orig = g.origin.values
        for o in origins:
            past = idx[(days < np.datetime64(o)) & (days >= np.datetime64(o - pd.Timedelta(days=364)))]
            if len(past) < 13 * 20 * (10 if b == "22-31" else 7): continue
            c = cov[past].mean(0); okk = np.where(c >= 0.80)[0]
            t.loc[idx[orig == o], "kopt"] = K[okk[0]] if len(okk) else K[-1]
    # v4: federal holidays and the day after get their own widening. Held-out coverage on those days was 67-75% with v3,
    # because one holiday effect in the models fits some holidays poorly. Pooled across lead buckets for sample size,
    # rolling two years of known targets, same 80% rule.
    from pandas.tseries.holiday import USFederalHolidayCalendar
    hol = set(USFederalHolidayCalendar().holidays("2014-01-01", "2028-12-31"))
    t["holx"] = t.day.isin(hol) | (t.day - pd.Timedelta(days=1)).isin(hol)
    for m, g in t[t.holx].groupby("measure"):
        days = g.day.values; idx = g.index.values; orig = g.origin.values
        for o in origins:
            sel = idx[orig == o]
            if not len(sel): continue
            past = idx[(days < np.datetime64(o)) & (days >= np.datetime64(o - pd.Timedelta(days=730)))]
            if len(past) < 300: continue
            c = cov[past].mean(0); okk = np.where(c >= 0.80)[0]
            t.loc[sel, "kopt"] = K[okk[0]] if len(okk) else K[-1]
    kk = t.kopt.values[:, None]; qc = med * np.exp(kk * lr)
    t["q_cal"] = list(qc)
    t["c80"] = (qc[:, 1] <= y[:, 0]) & (y[:, 0] <= qc[:, 17]); t["c90"] = (qc[:, 0] <= y[:, 0]) & (y[:, 0] <= qc[:, 18])
    t["c80_raw"] = (q[:, 1] <= y[:, 0]) & (y[:, 0] <= q[:, 17])
    t["pin_cal"] = np.mean(np.maximum(Q * (y - qc), (Q - 1) * (y - qc)), 1) / y[:, 0]
    t["pin_raw"] = pin[:, list(K).index(1.0)]
    t["w80"] = (qc[:, 17] - qc[:, 1]) / y[:, 0]
    t["period"] = np.where(t.origin < S.HOLD0, "tuning", "held-out")
    t["group"] = t.lead.map(lambda L: next(k for k, (a, b) in S.REPORT.items() if a <= L <= b))
    s = t.groupby(["period", "measure", "group"]).agg(n=("y", "size"), cov80_raw=("c80_raw", "mean"), cov80=("c80", "mean"),
            cov90=("c90", "mean"), width80=("w80", "mean"), pin_raw=("pin_raw", "mean"), pin_cal=("pin_cal", "mean"), k_mean=("kopt", "mean"), shift_abs=("shift", lambda v: 100 * np.abs(v).mean()))
    s[["cov80_raw", "cov80", "cov90", "width80", "pin_raw", "pin_cal"]] *= 100
    print(s.round(2).to_string())
    t[["region", "origin", "lead", "day", "measure", "kopt", "shift", "holx", "q_cal", "y", "c80", "c90", "pin_cal", "w80", "period", "group"]].to_pickle(f"{BT}/calibrated.pkl")
    s.to_csv(f"{BT}/calibration_summary.csv")
