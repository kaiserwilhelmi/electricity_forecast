"""Grade frozen forecasts once their target days are known. Append-only: a scored row is never rescored, and the
actual used is stored with it, so later EIA revisions do not change the record.
A target day is graded when it ended at least 3 days ago and all 24 of its hours passed the data screen."""
import os, json, glob, numpy as np, pandas as pd
from . import core as E, bench as B, demand as DM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/results/live_scores.csv"
COLS = ["origin", "region", "lead", "day", "measure", "holx", "y", "q05", "q10", "q50", "q90", "q95", "k", "pinball",
        "model_ape", "pastwx_ape", "normal_ape", "flat_week_ape", "operator_ape", "graded_utc"]

def main(today=None):
    today = pd.Timestamp(today or pd.Timestamp.now("UTC").tz_localize(None).normalize())
    done = pd.read_csv(OUT, parse_dates=["origin", "day"]) if os.path.exists(OUT) else pd.DataFrame(columns=COLS)
    seen = set(zip(done.origin.astype(str).str[:10], done.region, done.day.astype(str).str[:10], done.measure))
    dem = DM.load(today - pd.Timedelta(days=120))
    acts = {r: B.actual_daily(dem, r) for r in E.REGIONS}
    rows = []; now = pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M")
    for f in sorted(glob.glob(f"{ROOT}/forecasts/*/*.json")):
        F = json.load(open(f)); o = F["origin"]
        for reg, r in F["regions"].items():
            act, opd = acts[reg]
            for x in r["days"]:
                d = pd.Timestamp(x["d"])
                if d > today - pd.Timedelta(days=3): continue
                for m in ("total", "peak"):
                    if (o, reg, x["d"], m) in seen: continue
                    y = act[m].get(d, np.nan)
                    if not np.isfinite(y): continue
                    q = np.array(x[m]["q"], float); qp = np.array(x[m]["pastwx"], float)
                    ape = lambda v: None if v is None or not np.isfinite(v) else round(float(abs(v / y - 1)), 6)
                    op = opd[m].get(d, np.nan) if x["lead"] == 1 else np.nan
                    rows.append([o, reg, x["lead"], x["d"], m, x["holx"], round(float(y), 1), *[round(float(q[i]), 1) for i in (0, 1, 9, 17, 18)],
                                 x[m]["k"], round(B.pinball(q, y) / y, 6), ape(q[9]), ape(qp[9]), ape(x[m]["normal"]), ape(x[m]["flat_week"]),
                                 ape(op), now])
    if rows:
        new = pd.DataFrame(rows, columns=COLS)
        new.to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
    print("graded", len(rows), "new rows")

if __name__ == "__main__":
    import sys; main(sys.argv[1] if len(sys.argv) > 1 else None)
