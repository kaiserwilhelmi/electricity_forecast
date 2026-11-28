"""Additive bias of GEFS 2 m temperature against ERA5, by region, valid month and lead day (days from the 00Z run).
Fitted on TUNING origins only (Oct 2020 - Dec 2023), then applied to every origin (plan rev 14, judge B13)."""
import sys, glob, os, numpy as np, pandas as pd
import elec as E
W=sys.argv[1]; pts=pd.read_csv(f"{W}/build/region_points.csv")
WX=E.load_era5([f"{W}/dl/era5",f"{W}/dl/era5_recent"],pts)
recs=[]
for f in sorted(glob.glob(f"{W}/dl/gefs/gefs_*.parquet")):
    D=pd.Timestamp(os.path.basename(f)[5:13])
    if not (pd.Timestamp("2020-10-01")<=D<=pd.Timestamp("2023-12-31")): continue
    g=pd.read_parquet(f); g=g[g["var"]=="TMP"]
    for reg in E.REGIONS:
        p=pts[pts.region==reg]; w=(p.weight/p.weight.sum()).values; cols=p.index.astype(str)
        t=pd.Series((g[cols].values-273.15)@w,index=g.index); x=pd.DataFrame({"valid":g.valid.values,"T":t.values})
        em=x.groupby("valid").T.mean()
        # same hourly interpolation as the backtest paths, so the hour-of-day term also corrects interpolation smoothing
        em=em.reindex(pd.date_range(em.index.min(),em.index.max(),freq="h")).interpolate(limit_area="inside")
        era=WX[reg]["T"].reindex(em.index)
        lead=((em.index-D)/pd.Timedelta(days=1)).astype(int)
        recs.append(pd.DataFrame({"region":reg,"origin":D,"month":em.index.month,"lead_day":np.minimum(lead,33),"hour":em.index.hour,"err":em.values-era.values}))
b=pd.concat(recs).dropna()
tab=b.groupby(["region","month","lead_day"]).err.agg(["mean","count"]).reset_index().rename(columns={"mean":"bias"})
tab.to_parquet(f"{W}/bt/gefs_bias.parquet",index=False)
# hour-of-day term: departure of each hour's error from that origin-day's mean error, pooled by lead week (0-4)
b["wk"]=np.minimum((b.lead_day-1)//7,4); b["dep"]=b.err-b.groupby(["region","origin","lead_day"]).err.transform("mean")
hr=b.groupby(["region","month","wk","hour"]).dep.agg(["mean","count"]).reset_index().rename(columns={"mean":"bias_hour"})
hr.to_parquet(f"{W}/bt/gefs_bias_hour.parquet",index=False)
print(hr[hr.region=="TEX"].groupby(["wk","hour"]).bias_hour.mean().unstack().round(2).to_string())
print(tab.groupby("region").bias.describe().round(2).to_string())
print(b.groupby("lead_day").err.agg(lambda s: np.sqrt(np.mean(s**2))).round(2).to_string())
