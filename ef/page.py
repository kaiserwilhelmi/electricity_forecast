"""Build the web page's data files in site/ from the latest frozen forecast, the actuals, the live scores and the
backtest results: data.json (forecast page), hist_<REGION>.json (track-record chart), card.json (home-page card)."""
import os, json, glob, numpy as np, pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from . import core as E, bench as B, demand as DM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = f"{ROOT}/site"; ST = f"{ROOT}/data/static"

def r2(v, s=1e3): return None if v is None or not np.isfinite(v) else round(float(v) / s, 2)

def frozen():
    out = {}
    for f in sorted(glob.glob(f"{ROOT}/forecasts/*/*.json")):
        F = json.load(open(f)); out[pd.Timestamp(F["origin"])] = F
    return out

def main():
    FS = frozen(); o = max(FS); F = FS[o]
    dem = DM.load(o - pd.DateOffset(years=12))
    out = {"origin": F["origin"], "issued_utc": F["issued_utc"], "sample": False, "members": F["members"], "regions": {}}
    card = {"origin": F["origin"], "sample": False, "regions": {}}
    for reg, R in F["regions"].items():
        act, _ = B.actual_daily(dem, reg)
        days = []
        for x in R["days"]:
            d = pd.Timestamp(x["d"]); rec = {"d": x["d"], "lead": x["lead"]}
            for m in ("total", "peak"):
                q = x[m]["q"]
                rec[m] = {"q05": r2(q[0]), "q10": r2(q[1]), "q50": r2(q[9]), "q90": r2(q[17]), "q95": r2(q[18]),
                          "normal": r2(x[m]["normal"] if x[m]["normal"] is not None else np.nan),
                          "normal_raw": r2(x[m]["normal_raw"] if x[m]["normal_raw"] is not None else np.nan),
                          "actual": r2(act[m].get(d, np.nan))}
            days.append(rec)
        # last 28 days through the issue day, with the latest earlier forecast for each day
        d0 = E.std_day(o + pd.Timedelta(hours=16), reg); hist = []
        bt = json.load(open(f"{ST}/hist_backtest/{reg}.json"))
        for d in pd.date_range(d0 - pd.Timedelta(days=27), periods=28, freq="D"):
            h = {"d": d.strftime("%Y-%m-%d"), "total": r2(act["total"].get(d, np.nan)), "peak": r2(act["peak"].get(d, np.nan)), "fc": None}
            for oo in sorted([k for k in FS if k < o and k >= o - pd.Timedelta(days=35)], reverse=True):
                hit = [x for x in FS[oo]["regions"][reg]["days"] if x["d"] == h["d"]]
                if hit:
                    x = hit[0]; h["fc"] = {"issued": FS[oo]["origin"], "lead": x["lead"],
                                          **{m: {"q10": r2(x[m]["q"][1]), "q50": r2(x[m]["q"][9]), "q90": r2(x[m]["q"][17])} for m in ("total", "peak")}}
                    break
            if h["fc"] is None:   # before the live record covers it: the backtest's forecast made 1 to 7 days before
                i = (d - pd.Timestamp(bt["f_total_start"])).days
                if 0 <= i < len(bt["f_total"]) and bt["f_total"][i]:
                    org = d - pd.Timedelta(days=((d.dayofweek - 2) % 7) or 7)   # weekly Wednesday backtest issue
                    h["fc"] = {"issued": org.strftime("%Y-%m-%d"), "lead": int((d - org).days), "backtest": True,
                               **{m: dict(zip(("q10", "q50", "q90"), bt[f"f_{m}"][i])) for m in ("total", "peak") if bt[f"f_{m}"][i]}}
            hist.append(h)
        out["regions"][reg] = {"name": R["name"], "tz": R["tz"], "days": days, "hist": hist}
        # home card: next 7 days against normal (scaled normal, else the plain five-year mean)
        s = n = 0; raw = False; ok = True
        for x in R["days"][:7]:
            nm = x["total"]["normal"]
            if nm is None: nm = x["total"]["normal_raw"]; raw = True
            if nm is None: ok = False; break
            s += x["total"]["q"][9]; n += nm
        q = R["days"][0]["total"]["q"]
        card["regions"][reg] = {"name": R["name"], "dev": round(100 * (s / n - 1), 1) if ok else None, "raw": raw, "d": R["days"][0]["d"],
                                "q50": r2(q[9]), "q10": r2(q[1]), "q90": r2(q[17])}
        # track-record file: actuals from July 2015, backtest forecasts (days 1-7 ahead) then live ones
        days_all = pd.date_range("2015-07-02", o, freq="D"); a = act.reindex(days_all)
        rec = {"region": reg, "start": days_all[0].strftime("%Y-%m-%d"),
               "total": [None if not np.isfinite(v) else round(float(v) / 1e3, 1) for v in a.total.values],
               "peak": [None if not np.isfinite(v) else round(float(v) / 1e3, 2) for v in a.peak.values]}
        for m, nd in (("total", 1), ("peak", 2)):
            fd = pd.date_range(bt[f"f_{m}_start"], o, freq="D"); vals = list(bt[f"f_{m}"]) + [None] * (len(fd) - len(bt[f"f_{m}"]))
            for oo, FF in FS.items():
                for x in FF["regions"][reg]["days"]:
                    i = (pd.Timestamp(x["d"]) - fd[0]).days
                    if x["lead"] <= 7 and 0 <= i < len(fd) and pd.Timestamp(x["d"]) <= o:
                        q = x[m]["q"]; vals[i] = [round(q[1] / 1e3, nd), round(q[9] / 1e3, nd), round(q[17] / 1e3, nd)]
            rec[f"f_{m}_start"] = fd[0].strftime("%Y-%m-%d"); rec[f"f_{m}"] = vals[:len(fd)]
        json.dump(rec, open(f"{SITE}/hist_{reg}.json", "w"), separators=(",", ":"))
    out["accuracy"] = json.load(open(f"{ST}/accuracy_backtest.json"))
    out["live"] = live_summary(o)
    out["check"] = latest_check(FS, dem)
    hn = USFederalHolidayCalendar().holidays(o - pd.Timedelta(days=40), o + pd.Timedelta(days=40), return_name=True)
    out["holidays"] = {d.strftime("%Y-%m-%d"): n.replace("Thanksgiving Day", "Thanksgiving").replace("Christmas Day", "Christmas") for d, n in hn.items()}
    json.dump(out, open(f"{SITE}/data.json", "w"), separators=(",", ":"))
    json.dump(card, open(f"{SITE}/card.json", "w"), separators=(",", ":"))
    print("page data for", F["origin"])

def latest_check(FS, dem):
    """The newest day that has both a day-ahead live forecast and EIA's posted actual, region by region. Actuals here
    are the latest EIA figures (they can still be revised); the permanent grade is in results/live_scores.csv."""
    fc = {}
    for oo, F in FS.items():
        for reg, R in F["regions"].items():
            x = R["days"][0]; fc.setdefault(x["d"], {})[reg] = (F["origin"], x)
    acts = {reg: B.actual_daily(dem, reg)[0] for reg in E.REGIONS}
    for d in sorted(fc, reverse=True):
        rows = {}
        for reg, (org, x) in fc[d].items():
            y = float(acts[reg]["total"].get(pd.Timestamp(d), np.nan)); q = x["total"]["q"]
            rows[reg] = {"name": E.NAMES[reg], "q10": r2(q[1]), "q50": r2(q[9]), "q90": r2(q[17]), "actual": r2(y),
                         "miss": None if not np.isfinite(y) else round(100 * (q[9] / y - 1), 1),
                         "in80": None if not np.isfinite(y) else bool(q[1] <= y <= q[17])}
        if any(r["actual"] is not None for r in rows.values()):
            return {"d": d, "issued": fc[d][next(iter(fc[d]))][0], "lead": 1, "regions": rows}
    first = min(fc) if fc else None
    return {"d": None, "next": first, "issued": fc[first][next(iter(fc[first]))][0] if first else None}

def live_summary(o):
    """Live record so far, by report group, pooled over regions: days scored and average miss of each forecast."""
    f = f"{ROOT}/results/live_scores.csv"
    if not os.path.exists(f): return {"first": None, "groups": {}}
    s = pd.read_csv(f)
    # headline record: scheduled runs only, one method at a time (the latest); manual runs are graded but left out here
    rf = f"{ROOT}/forecasts/runs.csv"
    if os.path.exists(rf):
        rr = pd.read_csv(rf, dtype=str); rr = rr[(rr.status == "made") & (rr.trigger == "scheduled")]
        meth = rr.method.iloc[-1] if len(rr) else None
        s = s[s.origin.astype(str).str[:10].isin(set(rr.origin[rr.method == meth]))]
    else: meth = None
    if s.empty: return {"first": None, "method": meth, "groups": {}}
    s["group"] = s.lead.map(B.group_of); out = {"first": str(s.origin.min()), "method": meth, "groups": {}}
    for m in ("total", "peak"):
        for g, x in s[s.measure == m].groupby("group"):
            r = {"n": int(len(x)), "model": round(100 * x.model_ape.mean(), 2)}
            for k in ("pastwx", "normal", "flat_week"):
                v = x[f"{k}_ape"].dropna(); r[k] = round(100 * v.mean(), 2) if len(v) else None
            op = x.dropna(subset=["operator_ape", "model_ape"])   # days both forecasts cover
            if len(op): r["op_n"] = int(len(op)); r["op"] = round(100 * op.operator_ape.mean(), 2); r["model_on_op"] = round(100 * op.model_ape.mean(), 2)
            r["cov80"] = round(100 * ((x.q10 <= x.y) & (x.y <= x.q90)).mean(), 1)
            out["groups"].setdefault(m, {})[g] = r
    return out

if __name__ == "__main__":
    main()
