"""Additive bias of GEFS dew point (from 2 m RH, Magnus) against ERA5, by region, valid month and lead day 1-10.
Built from the same hourly paths the backtest uses, TUNING origins only (Oct 2020 - Dec 2023). Beyond 240 h the
backtest fills dew point from climatological depression, so no correction is needed there."""
import sys, os, glob, numpy as np, pandas as pd
W = sys.argv[1]
sys.argv = [sys.argv[0], W, "all"]
import backtest as B
B.bias_td = None
recs = []
for f in sorted(glob.glob(f"{W}/dl/gefs/gefs_*.parquet")):
    D = pd.Timestamp(os.path.basename(f)[5:13])
    if not (pd.Timestamp("2020-10-01") <= D <= pd.Timestamp("2023-12-31")): continue
    for reg in B.E.REGIONS:
        gp = B.gefs_paths(D, reg)
        m = pd.concat([v["Td"] for v in gp.values()], axis=1).mean(axis=1)
        m = m[(m.index >= D + pd.Timedelta(hours=24)) & (m.index < D + pd.Timedelta(hours=240))].dropna()
        era = B.WX[reg]["Td"].reindex(m.index)
        lead = ((m.index - D) / pd.Timedelta(days=1)).astype(int)
        recs.append(pd.DataFrame({"region": reg, "month": m.index.month, "lead_day": lead, "err": m.values - era.values}))
b = pd.concat(recs).dropna()
tab = b.groupby(["region", "month", "lead_day"]).err.agg(["mean", "count"]).reset_index().rename(columns={"mean": "bias_td"})
tab.to_parquet(f"{W}/bt/gefs_bias_td.parquet", index=False)
print(tab.groupby("region").bias_td.mean().round(2).to_string())
