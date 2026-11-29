"""Write data/static/accuracy_backtest.json, the held-out accuracy table the page shows ("How it has done").

Run after backtest.py, evaluate.py and calibrate.py, from this folder, with the backtest work folder W:
    python accuracy_backtest.py W ../../data/static/accuracy_backtest.json

Errors come from W/bt/scores.pkl (evaluate.py). Range coverage and width come from the calibrated run
(W/bt/calibrated.pkl, calibrate.py v4), so they are after range calibration. The better/tie/worse words come from the
pre-named Diebold-Mariano tests in W/bt/tests.csv (Holm-adjusted p < 0.05).

Day counts:
- n: region-days where the model and all three simple benchmarks have a value.
- op_n: day-1 region-days where both the grid operators' day-ahead forecast and the model have a value, so the operator
  comparison is always on the same days. (The page file committed on Nov 28 2026 was written by an earlier version
  that required only the operator forecast; it is regenerated with this filter at the next backtest run.)
"""
import sys, json, numpy as np, pandas as pd
import score as S, elec as E

W = sys.argv[1]; OUT = sys.argv[2]; BT = f"{W}/bt"
cal = pd.read_pickle(f"{BT}/calibrated.pkl")
sc = pd.read_pickle(f"{BT}/scores.pkl"); sc = sc[sc.period == "held-out"].copy()
sc["group"] = sc.lead.map(lambda L: next(k for k, (a, b) in S.REPORT.items() if a <= L <= b))
tt = pd.read_csv(f"{BT}/tests.csv")
cal_h = cal[cal.period == "held-out"]

def word(region, m, g, bench):
    r = tt[(tt.region == ("pooled" if region == "ALL" else region)) & (tt.measure == m) & (tt.group == g) & (tt.benchmark == bench)]
    if r.empty or not np.isfinite(r.p_holm.iloc[0]): return None
    if r.p_holm.iloc[0] >= 0.05: return "tie"
    return "better" if r.mean_diff_pct.iloc[0] < 0 else "worse"

acc = {}
for region in ["ALL"] + E.REGIONS:
    acc[region] = {}
    for m in ("total", "peak"):
        acc[region][m] = {}
        for g in S.REPORT:
            d = sc[(sc.measure == m) & (sc.group == g)]
            if region != "ALL": d = d[d.region == region]
            dd = d[d.model_ok & d.pastwx_ok & d.flat_week_ok & d.normal_ok]
            r = {"n": int(len(dd))}
            for k in ("model", "pastwx", "normal", "flat_week"): r[k] = round(100 * float(dd[f"{k}_ape"].mean()), 2)
            o = d[d.operator_ok.astype(bool) & d.model_ok.astype(bool)] if g == "day 1" else d.iloc[:0]
            if len(o):
                r["op_n"] = int(len(o)); r["op"] = round(100 * float(o.operator_ape.mean()), 2)
                r["model_on_op"] = round(100 * float(o.model_ape.mean()), 2)
            c = cal_h[(cal_h.measure == m) & (cal_h.group == g)]
            if region != "ALL": c = c[c.region == region]
            r["cov80"] = round(100 * float(c.c80.mean()), 1); r["cov90"] = round(100 * float(c.c90.mean()), 1)
            r["width80"] = round(100 * float(c.w80.mean()), 1)
            r["words"] = {b: word(region, m, g, b) for b in ("pastwx", "normal", "flat_week")}
            acc[region][m][g] = r

json.dump(acc, open(OUT, "w"), separators=(",", ":"), default=float)
print("wrote", OUT)
